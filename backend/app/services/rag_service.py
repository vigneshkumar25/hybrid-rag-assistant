"""The RAG pipeline (M7, Phase 1 "naive RAG").

question -> query embedding -> ChromaDB top-k -> similarity threshold -> grounded prompt
-> OpenAI -> answer with citations, retrieved chunks, scores, token usage, cost and timings.

* If no chunk reaches ``min_similarity``, the answer is "not found" and OpenAI is not
  called: nothing is generated without documentation to ground it.
* If generation fails, ``GenerationError`` propagates. There is no fallback answer.
* Logs carry counts, timings, token usage and cost, never the question, the prompt or the
  retrieved text.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from backend.app.core.config import RagConfig
from backend.app.repositories.chroma_repository import SearchFilter, SearchHit
from backend.app.services.citation_service import Citation, resolve_citations
from backend.app.services.generation_service import Generator, PricingTable
from backend.app.services.prompt_builder import build_prompt, is_not_covered
from backend.app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = (
    "I could not find this in the indexed TT-Metalium documentation, so I have not generated "
    "an answer. Try rephrasing the question, or ask about TT-Metalium kernels, circular "
    "buffers, data movement, compute or host APIs."
)
STATUS_ANSWERED = "answered"
STATUS_NOT_COVERED = "not_covered"  # the model found the excerpts insufficient
STATUS_NOT_FOUND = "not_found"  # no chunk reached the similarity threshold; no LLM call


class QuestionError(ValueError):
    """The question is empty or too long."""


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    label: str | None  # "S1", ... if sent to the LLM
    chunk_id: str
    page_title: str
    section_heading: str
    url: str
    category: str
    similarity: float
    distance: float
    above_threshold: bool
    content: str


@dataclass(frozen=True)
class Usage:
    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cost_usd: float | None  # estimate; None if the model is not in the pricing table
    pricing_as_of: str


@dataclass(frozen=True)
class RagAnswer:
    status: str
    answer: str
    citations: list[Citation]
    chunks: list[RetrievedChunk]
    usage: Usage | None  # None when OpenAI was not called
    truncated: bool
    unknown_citation_labels: list[str]
    min_similarity: float
    timings_ms: dict[str, float]


class RagService:
    def __init__(
        self,
        retrieval: RetrievalService,
        generator: Generator,
        config: RagConfig,
        pricing: PricingTable,
    ) -> None:
        self._retrieval = retrieval
        self._generator = generator
        self._config = config
        self._pricing = pricing

    @property
    def config(self) -> RagConfig:
        return self._config

    def answer(
        self, question: str, *, top_k: int | None = None, filters: SearchFilter | None = None
    ) -> RagAnswer:
        text = " ".join(question.split())
        if not text:
            raise QuestionError("the question is empty")
        if len(text) > self._config.max_question_chars:
            raise QuestionError(
                f"the question is longer than {self._config.max_question_chars} characters"
            )
        started = time.perf_counter()
        retrieval = self._retrieval.retrieve(text, top_k=top_k, filters=filters)
        timings = {"embed": retrieval.embed_ms, "search": retrieval.search_ms}
        if retrieval.rerank_ms:
            timings["rerank"] = retrieval.rerank_ms

        if not retrieval.relevant:
            timings["total"] = (time.perf_counter() - started) * 1000
            logger.info(
                "not found: retrieved=%d best_similarity=%s threshold=%.2f total_ms=%.0f",
                len(retrieval.hits),
                f"{retrieval.hits[0].similarity:.3f}" if retrieval.hits else "none",
                retrieval.min_similarity,
                timings["total"],
            )
            return RagAnswer(
                status=STATUS_NOT_FOUND,
                answer=NOT_FOUND_ANSWER,
                citations=[],
                chunks=self._chunks(retrieval.hits, {}, retrieval.min_similarity),
                usage=None,
                truncated=False,
                unknown_citation_labels=[],
                min_similarity=retrieval.min_similarity,
                timings_ms=_rounded(timings),
            )

        prompt = build_prompt(text, retrieval.relevant, self._config.max_context_chars)
        generation = self._generator.generate(prompt.instructions, prompt.input)
        timings["generate"] = generation.latency_ms
        cited = resolve_citations(generation.text, prompt.sources)
        labels = {source.hit.chunk_id: source.label for source in prompt.sources}
        status = STATUS_NOT_COVERED if is_not_covered(cited.text) else STATUS_ANSWERED
        usage = Usage(
            model=generation.model,
            input_tokens=generation.input_tokens,
            cached_input_tokens=generation.cached_input_tokens,
            output_tokens=generation.output_tokens,
            reasoning_tokens=generation.reasoning_tokens,
            total_tokens=generation.input_tokens + generation.output_tokens,
            cost_usd=self._pricing.cost(
                self._config.model,
                generation.input_tokens,
                generation.cached_input_tokens,
                generation.output_tokens,
            ),
            pricing_as_of=self._pricing.as_of,
        )
        timings["total"] = (time.perf_counter() - started) * 1000
        logger.info(
            "%s: retrieved=%d used=%d context_chars=%d citations=%d unknown_labels=%d "
            "tokens_in=%d tokens_out=%d cost_usd=%s truncated=%s total_ms=%.0f",
            status,
            len(retrieval.hits),
            len(prompt.sources),
            prompt.context_chars,
            len(cited.citations),
            len(cited.unknown_labels),
            usage.input_tokens,
            usage.output_tokens,
            "unknown" if usage.cost_usd is None else f"{usage.cost_usd:.6f}",
            generation.truncated,
            timings["total"],
        )
        return RagAnswer(
            status=status,
            answer=cited.text,
            citations=cited.citations,
            chunks=self._chunks(retrieval.hits, labels, retrieval.min_similarity),
            usage=usage,
            truncated=generation.truncated,
            unknown_citation_labels=cited.unknown_labels,
            min_similarity=retrieval.min_similarity,
            timings_ms=_rounded(timings),
        )

    @staticmethod
    def _chunks(
        hits: list[SearchHit], labels: dict[str, str], threshold: float
    ) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                rank=hit.rank,
                label=labels.get(hit.chunk_id),
                chunk_id=hit.chunk_id,
                page_title=hit.metadata.page_title,
                section_heading=hit.metadata.section_heading,
                url=hit.metadata.section_url,
                category=hit.metadata.category,
                similarity=hit.similarity,
                distance=hit.distance,
                above_threshold=hit.similarity >= threshold,
                content=hit.content,
            )
            for hit in hits
        ]


def _rounded(timings: dict[str, float]) -> dict[str, float]:
    return {name: round(value, 1) for name, value in timings.items()}
