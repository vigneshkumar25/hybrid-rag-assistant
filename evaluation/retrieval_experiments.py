"""Retrieval experiments (evaluation step 3): try search variants against the dense baseline.

    python -m evaluation.retrieval_experiments

Free and local: nothing in the chatbot changes. Every variant ranks the same 491 chunks for
the same questions and is scored with retrieval_eval.score_question, so numbers are directly
comparable with the baseline report. Variants:

* dense            the chatbot today: cosine similarity on the stored vectors (exact search)
* dense-noinstr    the same without bge's query instruction in front of the question
* dense-cap1/2     dense, but at most 1 or 2 chunks per page in the ranking
* bm25             keyword search only (Okapi BM25 over title, headings, API names and text)
* hybrid           dense and BM25 merged with reciprocal rank fusion (RRF, k=60)
* hybrid-cap1/2    hybrid with the per-page cap

The chatbot drops chunks below min_similarity (cosine) before calling the LLM, so "gated"
answer@5 counts only top-5 chunks that would pass that filter, and the out-of-scope rows show
whether questions are still refused. Paired wins/losses against the baseline (with an exact
sign-test p-value) say more than overlapping intervals: all variants see the same questions.
Writes data/evaluation/results/experiments_<UTC time>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from evaluation.retrieval_eval import QUESTIONS, RESULTS_DIR, load_questions, score_question, wilson

RRF_K = 60
DEPTH = 10  # ranks scored per question (as in retrieval_eval)
STOPWORDS = set(
    "a an and are as at be by can do does for from how i in is it its of on or that the this "
    "to use used what when where which with you your into my me we our should there their".split()
)


# -- keyword search -----------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercase words; snake_case API names count whole and by part (cb_wait_front -> 4)."""
    out: list[str] = []
    for word in re.findall(r"[a-z0-9_]+", text.lower()):
        if word in STOPWORDS:
            continue
        out.append(word)
        parts = [p for p in word.split("_") if p and p not in STOPWORDS]
        if len(parts) > 1:
            out.extend(parts)
    return out


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) over a fixed list of documents."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg = statistics.mean(self.lengths)
        df = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        terms = [t for t in tokenize(query) if t in self.idf]
        out = np.zeros(len(self.docs))
        for i, (doc, length) in enumerate(zip(self.docs, self.lengths, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            for t in terms:
                f = doc.get(t, 0)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return out


# -- ranking helpers ------------------------------------------------------------------------


def order(scores: np.ndarray) -> list[int]:
    """Indices by descending score; ties broken by index so runs are repeatable."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf(*rankings: list[int], k: int = RRF_K) -> list[int]:
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            fused[i] += 1 / (k + rank)
    return sorted(fused, key=lambda i: (-fused[i], i))


def cap_per_page(ranking: list[int], pages: list[str], cap: int) -> list[int]:
    seen: Counter[str] = Counter()
    out = []
    for i in ranking:
        if seen[pages[i]] < cap:
            seen[pages[i]] += 1
            out.append(i)
    return out


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial p-value on the questions where the two variants differ."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 3)


# -- experiment -----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from backend.app.core.config import load_rag_config, load_settings
    from backend.app.repositories.chroma_repository import ChromaRepository, ChunkMetadata
    from backend.app.repositories.chroma_repository import load_config as load_store_config
    from backend.app.services.embedding_service import EmbeddingService
    from backend.app.services.embedding_service import load_config as load_embedding_config

    settings = load_settings()
    gate = load_rag_config(settings.rag_config).min_similarity
    embedding_config = load_embedding_config(settings.embedding_config)
    questions = load_questions(args.questions)
    with ChromaRepository.open(load_store_config(settings.vector_store_config)) as repository:
        repository.check_ready(embedding_config)
        stored = repository._get().get(include=["documents", "metadatas", "embeddings"])  # noqa: SLF001
    ids: list[str] = list(stored["ids"])
    contents: list[str] = [d or "" for d in stored["documents"]]
    metas = [ChunkMetadata.from_chroma(m or {}) for m in stored["metadatas"]]
    vectors = np.asarray(stored["embeddings"], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    pages = [m.doc_id for m in metas]

    keyword = BM25(
        [
            " ".join([m.page_title, *m.heading_path, *m.api_names, text])
            for m, text in zip(metas, contents, strict=True)
        ]
    )
    embedder = EmbeddingService.load(embedding_config)
    texts = [q["question"] for q in questions]
    with_instruction = embedder.embed_queries(texts)
    no_instruction = embedder.embed_passages(texts)  # passage_instruction is empty for bge v1.5

    variants: dict[str, Callable[[int], list[int]]] = {}
    dense_sims = vectors @ with_instruction.T  # chunks x questions
    plain_sims = vectors @ no_instruction.T
    dense = [order(dense_sims[:, j]) for j in range(len(questions))]
    plain = [order(plain_sims[:, j]) for j in range(len(questions))]
    bm25 = [order(keyword.scores(t)) for t in texts]
    hybrid = [rrf(dense[j], bm25[j]) for j in range(len(questions))]
    variants["dense"] = lambda j: dense[j]
    variants["dense-noinstr"] = lambda j: plain[j]
    variants["dense-cap2"] = lambda j: cap_per_page(dense[j], pages, 2)
    variants["dense-cap1"] = lambda j: cap_per_page(dense[j], pages, 1)
    variants["bm25"] = lambda j: bm25[j]
    variants["hybrid"] = lambda j: hybrid[j]
    variants["hybrid-cap2"] = lambda j: cap_per_page(hybrid[j], pages, 2)
    variants["hybrid-cap1"] = lambda j: cap_per_page(hybrid[j], pages, 1)

    def hits(name: str, j: int) -> list[SimpleNamespace]:
        sims = plain_sims if name == "dense-noinstr" else dense_sims
        return [
            SimpleNamespace(
                rank=rank,
                chunk_id=ids[i],
                content=contents[i],
                metadata=metas[i],
                similarity=float(sims[i, j]),
            )
            for rank, i in enumerate(variants[name](j)[:DEPTH], start=1)
        ]

    results: dict[str, Any] = {}
    for name in variants:
        rows = []
        for j, q in enumerate(questions):
            top = hits(name, j)
            row = score_question(q, top)
            passed = [h for h in top[:5] if h.similarity >= gate]
            row["refused"] = not passed  # the chatbot would answer "not found" without OpenAI
            if q["type"] != "out_of_scope":
                text = " ".join(h.content.lower() for h in passed)
                row["gated_answer@5"] = int(all(t in text for t in q.get("answer_terms", [])))
            rows.append(row)
        results[name] = rows

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "chunks": len(ids),
        "min_similarity_gate": gate,
        "rrf_k": RRF_K,
        "summary": {name: summarize(rows, results["dense"]) for name, rows in results.items()},
        "per_question": {
            name: [
                {k: v for k, v in r.items() if k != "top10"} | {"top5": r["top10"][:5]}
                for r in rows
            ]  # fmt: skip
            for name, rows in results.items()
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"experiments_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_report(report, results, out)
    return 0


def summarize(rows: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["type"] != "out_of_scope"]
    base = {r["id"]: r for r in baseline}
    out: dict[str, Any] = {"n": len(answerable)}
    for key in ("hit@1", "hit@3", "hit@5", "recall@5", "rr", "answer@5", "gated_answer@5"):
        out[key] = round(statistics.mean(r[key] for r in answerable), 3)
    for key in ("hit@5", "answer@5", "gated_answer@5"):
        out[f"{key}_ci95"] = wilson(sum(r[key] for r in answerable), len(answerable))
        wins = [r["id"] for r in answerable if r[key] > base[r["id"]][key]]
        losses = [r["id"] for r in answerable if r[key] < base[r["id"]][key]]
        out[f"{key}_vs_dense"] = {"wins": wins, "losses": losses,
                                  "p": sign_test(len(wins), len(losses))}  # fmt: skip
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    out["out_of_scope_refused"] = [r["id"] for r in oos if r["refused"]]
    out["answerable_refused"] = [r["id"] for r in answerable if r["refused"]]
    out["multi_recall@5"] = round(
        statistics.mean(r["recall@5"] for r in answerable if r["type"] == "multi"), 3
    )
    return out


def print_report(report: dict[str, Any], results: dict[str, Any], out: Path) -> None:
    print(
        f"\nRetrieval experiments: {report['chunks']} chunks, gate {report['min_similarity_gate']}"
    )
    head = ["hit@1", "hit@5", "MRR", "rec@5", "multi", "ans@5", "gated"]
    print(f"{'variant':14s} " + " ".join(f"{h:>6s}" for h in head) + "  answer@5 vs dense")
    for name, s in report["summary"].items():
        cells = [s["hit@1"], s["hit@5"], s["rr"], s["recall@5"], s["multi_recall@5"],
                 s["answer@5"], s["gated_answer@5"]]  # fmt: skip
        vs = s["answer@5_vs_dense"]
        diff = f"+{len(vs['wins'])} / -{len(vs['losses'])} (p={vs['p']})"
        print(f"{name:14s} " + " ".join(f"{c:6.2f}" for c in cells) + f"  {diff}")
    print(
        "\nRefusals before any OpenAI call (out-of-scope should all be refused only if off-topic):"
    )
    for name, s in report["summary"].items():
        print(f"  {name:14s} out-of-scope {s['out_of_scope_refused']}  answerable "
              f"{s['answerable_refused']}")  # fmt: skip
    print("\nPer variant, answer@5 wins and losses against dense:")
    for name, s in report["summary"].items():
        vs = s["answer@5_vs_dense"]
        if vs["wins"] or vs["losses"]:
            print(f"  {name:14s} wins {vs['wins']}  losses {vs['losses']}")
    still = {name: [r["id"] for r in rows if r["type"] != "out_of_scope" and not r["answer@5"]]
             for name, rows in results.items()}  # fmt: skip
    print("\nAnswer words still missing from the top 5:")
    for name, missing in still.items():
        print(f"  {name:14s} {missing}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    raise SystemExit(main())
