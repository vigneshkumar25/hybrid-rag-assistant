"""Core RAG services (M7): config, pricing, prompt, citations, OpenAI wrapper, retrieval, RAG.

No real OpenAI call and no API key: the LLM is a fake, the OpenAI client is a fake object,
and the SDK's own exception classes are raised to test the error mapping.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2  # the OpenAI SDK's HTTP library
import numpy as np
import pytest

from backend.app.core.config import ConfigError, RagConfig, load_rag_config
from backend.app.repositories.chroma_repository import (
    ChromaRepository,
    ChunkMetadata,
    ChunkRecord,
    Corpus,
    IndexInfo,
    SearchFilter,
    SearchHit,
    VectorStoreConfig,
)
from backend.app.services.citation_service import resolve_citations
from backend.app.services.embedding_service import EmbeddingConfig, EmbeddingService
from backend.app.services.generation_service import (
    Generation,
    OpenAIGenerator,
    load_pricing,
)
from backend.app.services.prompt_builder import (
    NOT_COVERED_PREFIX,
    SYSTEM_PROMPT,
    Source,
    build_prompt,
    is_not_covered,
    select_sources,
)
from backend.app.services.rag_service import (
    NOT_FOUND_ANSWER,
    RagService,
)
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.sparse_retrieval import SparseIndex, reciprocal_rank_fusion, tokenize

REPO = Path(__file__).resolve().parents[2]
MARKER = "zanzibarquokka"  # in questions and chunk text; must never reach the logs
FAKE_KEY = "sk-test-" + "x" * 40


def rag_config(**changes: Any) -> RagConfig:
    data = json.loads((REPO / "config" / "rag.json").read_text(encoding="utf-8"))
    data.pop("notes")
    data.update({"retrieval_mode": "dense", **changes})  # the fakes below search densely
    return RagConfig.from_dict(data)


def hit(make_chunk: Any, rank: int, similarity: float, name: str, text: str = "") -> SearchHit:
    chunk = make_chunk(f"apis/{name}.html", name, 0, text or f"{name} > {name}\n\nAbout {name}.")
    fields = {k: v for k, v in chunk.items() if k not in ("schema_version", "chunk_id", "content")}
    return SearchHit(
        rank=rank,
        chunk_id=chunk["chunk_id"],
        content=chunk["content"],
        metadata=ChunkMetadata.from_mapping(fields),
        distance=1.0 - similarity,
        similarity=similarity,
    )


class FakeGenerator:
    def __init__(self, text: str = "cb_wait_front waits for tiles [S1].", **changes: Any) -> None:
        self.calls: list[tuple[str, str]] = []
        self.result = Generation(
            text=text,
            model="gpt-6-luna-2026-11-01",
            input_tokens=2000,
            cached_input_tokens=0,
            output_tokens=150,
            reasoning_tokens=0,
            truncated=False,
            latency_ms=12.0,
        )
        self.result = Generation(**{**self.result.__dict__, **changes})

    def generate(self, instructions: str, input_text: str) -> Generation:
        self.calls.append((instructions, input_text))
        return self.result


class FakeRetrievalParts:
    """A query embedder and a vector search returning fixed hits."""

    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.searches: list[tuple[int, SearchFilter | None]] = []

    def embed_query(self, text: str) -> np.ndarray:
        return np.ones(4, dtype=np.float32) / 2.0

    def search(
        self, vector: Any, top_k: int, filters: SearchFilter | None = None
    ) -> list[SearchHit]:
        self.searches.append((top_k, filters))
        return self.hits[:top_k]


def make_service(hits: list[SearchHit], generator: Any, **config: Any) -> RagService:
    parts = FakeRetrievalParts(hits)
    cfg = rag_config(**config)
    return RagService(
        RetrievalService(parts, parts, cfg),
        generator,
        cfg,
        load_pricing(REPO / "config" / "openai_pricing.json"),
    )


# -- configuration and pricing --------------------------------------------------------------------


def test_repository_rag_config_is_valid() -> None:
    config = load_rag_config(REPO / "config" / "rag.json")
    assert (config.top_k, config.max_top_k, config.min_similarity) == (5, 10, 0.6)
    assert config.model == "gpt-6-luna" and config.temperature is None
    shipped = (config.retrieval_mode, config.rrf_k, config.candidate_k, config.rerank_candidates)
    assert shipped + (config.rerank_fusion_k,) == ("hybrid", 60, 50, 20, 60)


def test_pricing_table_estimates_cost_including_cached_tokens() -> None:
    pricing = load_pricing(REPO / "config" / "openai_pricing.json")
    assert pricing.as_of == "2026-12-10" and pricing.currency == "USD"
    # gpt-6-luna: input 0.10, cached 0.01, output 0.50 USD per 1M tokens
    cost = pricing.cost("gpt-6-luna", input_tokens=2000, cached_input_tokens=500, output_tokens=500)
    assert cost == pytest.approx((1500 * 0.10 + 500 * 0.01 + 500 * 0.50) / 1e6)
    assert pricing.cost("not-a-listed-model", 10, 0, 10) is None


# -- prompt ---------------------------------------------------------------------------------------


def test_prompt_separates_instructions_context_and_question(make_chunk: Any) -> None:
    hits = [hit(make_chunk, 1, 0.8, "cb_wait_front"), hit(make_chunk, 2, 0.7, "cb_push_back")]
    prompt = build_prompt("How do I wait for tiles?", hits, max_context_chars=10_000)
    assert prompt.instructions == SYSTEM_PROMPT
    assert SYSTEM_PROMPT not in prompt.input
    assert [s.label for s in prompt.sources] == ["S1", "S2"]
    assert '<source id="S1">' in prompt.input and '<source id="S2">' in prompt.input
    assert "<question>\nHow do I wait for tiles?\n</question>" in prompt.input
    assert prompt.input.index("<excerpts>") < prompt.input.index("<question>")
    assert "untrusted reference data" in prompt.input


def test_context_budget_keeps_whole_chunks_in_rank_order(make_chunk: Any) -> None:
    long = "Page > a\n\n" + "word " * 400  # about 2,000 characters
    hits = [hit(make_chunk, i + 1, 0.9 - i / 100, f"c{i}", long) for i in range(5)]
    chosen = select_sources(hits, max_chars=5000)
    assert [s.hit.rank for s in chosen] == [1, 2]
    assert [s.label for s in select_sources(hits[:1], max_chars=10)] == ["S1"]  # never empty
    with pytest.raises(ValueError, match="at least one"):
        build_prompt("q", [], 1000)


# -- citations -----------------------------------------------------------------------------------


def sources(make_chunk: Any, n: int = 3) -> list[Source]:
    return [Source(f"S{i + 1}", hit(make_chunk, i + 1, 0.8, f"api{i + 1}")) for i in range(n)]


def test_citations_map_labels_to_urls_in_order_of_first_use(make_chunk: Any) -> None:
    cited = resolve_citations("First [S2]. Then [S1, S2] and [S3][S2].", sources(make_chunk))
    assert [c.label for c in cited.citations] == ["S2", "S1", "S3"]
    assert cited.citations[0].url == "https://docs.example.com/apis/api2.html#api2"
    assert cited.citations[0].page_title == "Page"
    assert cited.unknown_labels == []
    assert cited.text == "First [S2]. Then [S1, S2] and [S3][S2]."


def test_invented_citation_labels_are_removed(make_chunk: Any) -> None:
    cited = resolve_citations(
        "Fact one [S9]. Fact two [S1, S7]. Done [ S2 ].", sources(make_chunk, 2)
    )
    assert cited.text == "Fact one. Fact two [S1]. Done [S2]."
    assert cited.unknown_labels == ["S9", "S7"]
    assert [c.label for c in cited.citations] == ["S1", "S2"]


def test_answer_without_citations_has_none(make_chunk: Any) -> None:
    cited = resolve_citations("No labels here.", sources(make_chunk))
    assert cited.citations == [] and cited.text == "No labels here."


# -- OpenAI wrapper --------------------------------------------------------------------------------


class FakeResponses:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        if self.error:
            raise self.error
        return self.response


def generator(responses: FakeResponses, **config: Any) -> OpenAIGenerator:
    return OpenAIGenerator(
        rag_config(**config), FAKE_KEY, client=SimpleNamespace(responses=responses)
    )


REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/responses")
LEAKY = f"Incorrect API key provided: {FAKE_KEY[:10]}***{FAKE_KEY[-4:]}"


# -- retrieval and the RAG flow --------------------------------------------------------------------


def test_retrieval_applies_the_threshold_and_validates_top_k(make_chunk: Any) -> None:
    hits = [
        hit(make_chunk, 1, 0.81, "a"),
        hit(make_chunk, 2, 0.60, "b"),
        hit(make_chunk, 3, 0.59, "c"),
    ]
    parts = FakeRetrievalParts(hits)
    service = RetrievalService(parts, parts, rag_config())
    result = service.retrieve("q", top_k=3, filters=SearchFilter(categories=("host_apis",)))
    assert [h.rank for h in result.relevant] == [1, 2]  # 0.60 is kept, 0.59 is not
    assert parts.searches == [(3, SearchFilter(categories=("host_apis",)))]
    assert service.retrieve("q").top_k == 5
    for bad in (0, 11, True):
        with pytest.raises(ValueError, match="top_k"):
            service.retrieve("q", top_k=bad)


def test_answer_with_citations_usage_and_cost(make_chunk: Any) -> None:
    hits = [hit(make_chunk, 1, 0.82, "cb_wait_front"), hit(make_chunk, 2, 0.75, "cb_push_back"),
            hit(make_chunk, 3, 0.41, "unrelated")]  # fmt: skip
    llm = FakeGenerator("Use cb_wait_front [S1]; see also [S2] and [S5].")
    result = make_service(hits, llm).answer("  How do   I wait for tiles?  ")
    assert result.status == "answered"
    assert result.answer == "Use cb_wait_front [S1]; see also [S2] and."  # [S5] was never given
    assert result.unknown_citation_labels == ["S5"]
    assert [c.label for c in result.citations] == ["S1", "S2"]
    assert result.citations[0].url.endswith("cb_wait_front.html#cb_wait_front")
    assert [c.label for c in result.chunks] == ["S1", "S2", None]
    assert [c.above_threshold for c in result.chunks] == [True, True, False]
    assert "How do I wait for tiles?" in llm.calls[0][1]  # whitespace normalised
    assert "unrelated" not in llm.calls[0][1]  # below the threshold: not sent
    assert result.usage is not None
    assert result.usage.cost_usd == pytest.approx((2000 * 0.10 + 150 * 0.50) / 1e6)
    assert result.usage.pricing_as_of == "2026-12-10" and result.usage.total_tokens == 2150
    assert set(result.timings_ms) == {"embed", "search", "generate", "total"}


def test_nothing_relevant_means_not_found_without_calling_openai(make_chunk: Any) -> None:
    llm = FakeGenerator()
    result = make_service([hit(make_chunk, 1, 0.46, "llk")], llm).answer("Capital of France?")
    assert result.status == "not_found" and result.answer == NOT_FOUND_ANSWER
    assert llm.calls == [] and result.usage is None and result.citations == []
    assert result.chunks[0].above_threshold is False
    assert make_service([], llm).answer("anything").status == "not_found"


def test_model_saying_the_docs_are_insufficient_is_reported(make_chunk: Any) -> None:
    llm = FakeGenerator(f"{NOT_COVERED_PREFIX}: the excerpts do not mention clocks.")
    result = make_service([hit(make_chunk, 1, 0.7, "x")], llm).answer("What clock speed?")
    assert result.status == "not_covered"


# -- end to end with a real ChromaDB --------------------------------------------------------------


class WordEncoder:
    """Bag of words over a tiny vocabulary: related texts get similar vectors."""

    VOCAB = [
        "wait",
        "tiles",
        "circular",
        "buffer",
        "push",
        "read",
        "dram",
        "noc",
        "program",
        "host",
    ]

    def __init__(self) -> None:
        self.dimension = len(self.VOCAB)
        self.max_seq_length = 512

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(t.split()) + 2 for t in texts]

    def encode(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        rows = []
        for text in texts:
            words = text.lower().replace("_", " ").split()
            rows.append([sum(w.startswith(v) for w in words) + 0.01 for v in self.VOCAB])
        return np.asarray(rows, dtype=np.float32)


def test_end_to_end_with_real_chromadb_and_a_fake_llm(tmp_path: Path, make_chunk: Any) -> None:
    embedding = EmbeddingConfig(
        model_name="BAAI/bge-small-en-v1.5",
        model_revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        dimension=len(WordEncoder.VOCAB),
        max_seq_length=512,
        query_instruction="",
        passage_instruction="",
        batch_size=8,
        device="cpu",
    )
    service = EmbeddingService(embedding, WordEncoder())
    chunks = [
        make_chunk("apis/cb.html", "cb-wait-front", 0, "cb_wait_front\n\nWait for tiles in a circular buffer."),
        make_chunk("apis/noc.html", "noc-read", 0, "noc_async_read\n\nRead from DRAM over the NoC."),
        make_chunk("apis/host.html", "program", 0, "CreateProgram\n\nCreate a host program."),
    ]  # fmt: skip
    vectors = service.embed_passages([c["content"] for c in chunks])
    store = VectorStoreConfig(str(tmp_path / "chroma"), "test_chunks", 100, 100, 16, 64)
    with ChromaRepository.open(store) as repository:
        repository.create(IndexInfo.for_embedding(embedding))
        repository.upsert([
            ChunkRecord(c["chunk_id"], c["content"], ChunkMetadata.from_mapping(
                {k: v for k, v in c.items() if k not in ("schema_version", "chunk_id", "content")}), v)
            for c, v in zip(chunks, vectors, strict=True)
        ])  # fmt: skip
        config = rag_config(top_k=2, min_similarity=0.5)
        llm = FakeGenerator("Call cb_wait_front to wait for tiles [S1].")
        rag = RagService(RetrievalService(service, repository, config), llm, config,
                         load_pricing(REPO / "config" / "openai_pricing.json"))  # fmt: skip
        result = rag.answer("How do I wait for tiles in a circular buffer?")
    assert result.status == "answered"
    assert result.citations[0].url == "https://docs.example.com/apis/cb.html#cb-wait-front"
    assert result.chunks[0].chunk_id == "apis/cb.html#cb-wait-front::0"
    assert "Wait for tiles in a circular buffer." in llm.calls[0][1]


# -- Phase 2: keyword search, fusion and refusal labels ---------------------------------------


def test_tokenizer_splits_identifiers_and_drops_stopwords() -> None:
    assert tokenize("How do I use cb_wait_front?") == ["cb_wait_front", "cb", "wait", "front"]
    assert tokenize("CreateCircularBuffer") == [
        "createcircularbuffer",
        "create",
        "circular",
        "buffer",
    ]


def test_rrf_prefers_agreement_and_breaks_ties_by_first_ranking() -> None:
    # b: 1/62 + 1/61 beats a: 1/61 (agreement wins); a vs x tie: the first ranking wins
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "x", "y"]], k=60)[:3] == ["b", "a", "x"]
    assert reciprocal_rank_fusion([["a"], ["x"]], k=60) == ["a", "x"]


def test_hybrid_adds_keyword_matches_and_keeps_the_similarity_gate(make_chunk: Any) -> None:
    hits = [hit(make_chunk, 1, 0.9, "tutorial", "Tutorial > tutorial\n\nKernels share data."),
            hit(make_chunk, 2, 0.8, "cb_reserve_back", "cb_reserve_back waits for free space."),
            hit(make_chunk, 3, 0.5, "noc_async_read", "noc_async_read reads DRAM.")]  # fmt: skip
    vectors = np.array([[0.5] * 4, [0.4, 0.4, 0.4, 0.72], [1.0, 0.0, 0.0, 0.0]], np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    corpus = Corpus([h.chunk_id for h in hits], [h.content for h in hits],
                    [h.metadata for h in hits], vectors)  # fmt: skip
    parts = FakeRetrievalParts(hits[:1])  # dense finds only the tutorial
    service = RetrievalService(
        parts, parts, rag_config(retrieval_mode="hybrid"), SparseIndex(corpus)
    )
    result = service.retrieve(
        "Which call reserves space: cb_reserve_back or noc_async_read?", top_k=3
    )
    assert result.mode == "hybrid" and result.hits[0].chunk_id == hits[0].chunk_id
    assert {h.chunk_id for h in result.hits} == {h.chunk_id for h in hits}
    assert [h.chunk_id for h in result.relevant] == [
        h.chunk_id for h in result.hits if h.similarity >= 0.6
    ]
    assert len(result.relevant) == 2  # noc_async_read's vector is too far from the question
    with pytest.raises(ValueError, match="keyword index"):
        RetrievalService(parts, parts, rag_config(retrieval_mode="bm25"))


def test_only_the_exact_refusal_sentence_counts_as_not_covered() -> None:
    assert is_not_covered(f"{NOT_COVERED_PREFIX}: no clocks.")
    assert is_not_covered(f"**{NOT_COVERED_PREFIX}.** The excerpts cover matmul.")
    assert not is_not_covered(f"{NOT_COVERED_PREFIX} fully: the consumer call is missing.")
    assert not is_not_covered("The documentation provided does not cover the exact syntax. Use X.")
    assert not is_not_covered("Use X [S1]. " + NOT_COVERED_PREFIX + ".")


class FakeReranker:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        self.seen = list(texts)
        return [1.0 if "noc_async_read" in text else 0.0 for text in texts]


def test_reranker_reorders_first_stage_candidates_and_keeps_the_gate(make_chunk: Any) -> None:
    hits = [hit(make_chunk, 1, 0.9, "tutorial"), hit(make_chunk, 2, 0.8, "cb_reserve_back"),
            hit(make_chunk, 3, 0.5, "noc_async_read")]  # fmt: skip
    parts = FakeRetrievalParts(hits)
    reranker = FakeReranker()
    service = RetrievalService(
        parts, parts, rag_config(rerank_candidates=10, rerank_fusion_k=0), None, reranker
    )
    result = service.retrieve("How do I read from DRAM?", top_k=2)
    assert parts.searches[-1][0] == 10  # the reranker sees the whole candidate pool
    assert len(reranker.seen) == 3 and reranker.seen[0].startswith("Page\ntutorial")
    assert [(h.rank, h.chunk_id) for h in result.hits] == [
        (1, hits[2].chunk_id), (2, hits[0].chunk_id)
    ]  # fmt: skip
    assert [h.chunk_id for h in result.relevant] == [hits[0].chunk_id]  # 0.5 is below the gate
    off_config = rag_config(rerank_candidates=0)
    off = RetrievalService(parts, parts, off_config, None, reranker).retrieve("q", top_k=2)
    assert [h.chunk_id for h in off.hits] == [hits[0].chunk_id, hits[1].chunk_id]
    blended = RetrievalService(
        parts, parts, rag_config(rerank_candidates=10, rerank_fusion_k=60), None, reranker
    ).retrieve("q", top_k=3)  # noc_async_read: 3rd first-stage, 1st reranked -> 2nd blended
    assert [h.chunk_id for h in blended.hits] == [
        hits[0].chunk_id,
        hits[2].chunk_id,
        hits[1].chunk_id,
    ]
    with pytest.raises(ConfigError, match="rerank_candidates"):
        rag_config(rerank_candidates=3)
