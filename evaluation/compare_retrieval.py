"""Phase 2 retrieval comparison: dense vs BM25 vs hybrid (RRF). Free and local.

    python -m evaluation.compare_retrieval

Runs the chatbot's own RetrievalService in each mode (same index, same embedding model) on:
* questions.jsonl            the hand-written Phase 1 set: the final comparison (test set);
* questions_generated.jsonl  69 model-written questions: used only to tune hybrid (dev set).

Tuning: every rrf_k in RRF_KS x candidate_k in CANDIDATE_KS is scored on the dev set; the
best by MRR@10 (ties: answer@5) is then reported on the test set next to the default (60, 50).

Both similarity-gate rules are reported (top 5, min_similarity from config/rag.json):
* per-chunk (today): only top-5 chunks with cosine >= min_similarity reach the LLM;
* best-chunk: refuse if the best top-5 chunk is below min_similarity, else send all 5.
"gated answer@5" = all answer words in the chunks the LLM would receive under that rule.

Writes data/evaluation/results/compare_<UTC time>.json.
"""

from __future__ import annotations

import json
import os
import re
import statistics
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.retrieval_eval import (
    QUESTIONS,
    RESULTS_DIR,
    load_questions,
    score_question,
    summarize,
    wilson,
)

GENERATED = Path("data/evaluation/questions_generated.jsonl")
RRF_KS = (10, 30, 60, 100)
CANDIDATE_KS = (20, 50, 100)
API_NAME = re.compile(r"`|\b[a-z0-9]+_[a-z0-9_]+\b|\b[A-Z][a-z]+[A-Z]\w*")


class CachedEmbedder:
    """Embeds each distinct question once; the time of the first call is recorded."""

    def __init__(self, embedder: Any) -> None:
        self._embedder = embedder
        self._cache: dict[str, Any] = {}
        self.first_call_ms: list[float] = []

    def embed_query(self, text: str) -> Any:
        if text not in self._cache:
            import time

            started = time.perf_counter()
            self._cache[text] = self._embedder.embed_query(text)
            self.first_call_ms.append((time.perf_counter() - started) * 1000)
        return self._cache[text]


def gate(question: dict[str, Any], hits: list[Any], threshold: float) -> dict[str, Any]:
    top = hits[:5]
    per_chunk = [h for h in top if h.similarity >= threshold]
    best = top if top and max(h.similarity for h in top) >= threshold else []
    out: dict[str, Any] = {"refused_per_chunk": not per_chunk, "refused_best": not best}
    terms = question.get("answer_terms", [])
    if question["type"] != "out_of_scope":
        for name, kept in (("per_chunk", per_chunk), ("best", best)):
            text = " ".join(h.content.lower() for h in kept)
            out[f"gated_answer@5_{name}"] = int(all(t in text for t in terms))
        out["chunks_dropped_by_per_chunk_rule"] = len(top) - len(per_chunk)
    return out


def run(service: Any, questions: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    rows, search_ms = [], []
    for q in questions:
        result = service.retrieve(q["question"], top_k=10)
        search_ms.append(result.search_ms)
        row = score_question(q, result.hits) | gate(q, result.hits, threshold)
        row["names_api"] = bool(API_NAME.search(q["question"]))
        rows.append(row)
    answerable = [r for r in rows if r["type"] != "out_of_scope"]
    summary = summarize(rows)["answerable"]
    for rule in ("per_chunk", "best"):
        key = f"gated_answer@5_{rule}"
        summary[key] = round(statistics.mean(r[key] for r in answerable), 3)
        summary[f"answerable_refused_{rule}"] = [
            r["id"] for r in answerable if r[f"refused_{rule}"]
        ]
        summary[f"out_of_scope_refused_{rule}"] = [
            r["id"] for r in rows if r["type"] == "out_of_scope" and r[f"refused_{rule}"]
        ]
    summary["chunks_dropped_by_per_chunk_rule"] = sum(
        r["chunks_dropped_by_per_chunk_rule"] for r in answerable
    )
    for flag, name in ((True, "with_api_name"), (False, "without_api_name")):
        part = [r for r in answerable if r["names_api"] == flag]
        if part:
            summary[name] = {
                "n": len(part),
                "hit@5": round(statistics.mean(r["hit@5"] for r in part), 3),
                "mrr@10": round(statistics.mean(r["rr"] for r in part), 3),
                "answer@5": round(statistics.mean(r["answer@5"] for r in part), 3),
            }
    summary["search_ms_p50"] = round(float(np.percentile(search_ms, 50)), 1)
    summary["search_ms_p95"] = round(float(np.percentile(search_ms, 95)), 1)
    return {"summary": summary, "rows": rows}


def paired(a: list[dict[str, Any]], b: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Questions where b beats / loses to a on a 0/1 metric, with an exact sign-test p."""
    import math

    base = {r["id"]: r for r in a}
    rows = [r for r in b if r["type"] != "out_of_scope"]
    wins = [r["id"] for r in rows if r[key] > base[r["id"]][key]]
    losses = [r["id"] for r in rows if r[key] < base[r["id"]][key]]
    n = len(wins) + len(losses)
    p = 1.0
    if n:
        tail = sum(math.comb(n, j) for j in range(min(len(wins), len(losses)) + 1)) / 2**n
        p = round(min(1.0, 2 * tail), 3)
    return {"wins": wins, "losses": losses, "p": p}


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from backend.app.core.config import load_rag_config, load_settings
    from backend.app.repositories.chroma_repository import ChromaRepository
    from backend.app.repositories.chroma_repository import load_config as load_store_config
    from backend.app.services.embedding_service import EmbeddingService
    from backend.app.services.embedding_service import load_config as load_embedding_config
    from backend.app.services.retrieval_service import RetrievalService
    from backend.app.services.sparse_retrieval import SparseIndex

    settings = load_settings()
    rag = load_rag_config(settings.rag_config)
    embedding_config = load_embedding_config(settings.embedding_config)
    sets = {"test": load_questions(QUESTIONS), "dev": load_questions(GENERATED)}
    results: dict[str, Any] = {"dev": {}, "test": {}}
    with ChromaRepository.open(load_store_config(settings.vector_store_config)) as repository:
        repository.check_ready(embedding_config)
        sparse = SparseIndex(repository.corpus())
        embedder = CachedEmbedder(EmbeddingService.load(embedding_config))

        def service(mode: str, rrf_k: int = 60, candidate_k: int = 50) -> Any:
            cfg = replace(rag, retrieval_mode=mode, rrf_k=rrf_k, candidate_k=candidate_k)
            return RetrievalService(embedder, repository, cfg, sparse)

        for name, questions in sets.items():
            for mode in ("dense", "bm25", "hybrid"):
                results[name][mode] = run(service(mode), questions, rag.min_similarity)
        grid = {}
        for rrf_k in RRF_KS:
            for candidate_k in CANDIDATE_KS:
                s = run(service("hybrid", rrf_k, candidate_k), sets["dev"], rag.min_similarity)
                grid[f"k{rrf_k}_c{candidate_k}"] = {
                    "rrf_k": rrf_k, "candidate_k": candidate_k,
                    **{m: s["summary"][m] for m in ("hit@1", "hit@5", "mrr@10", "answer@5",
                                                    "ndcg@10")},
                }  # fmt: skip
        best = max(grid.values(), key=lambda g: (g["mrr@10"], g["answer@5"]))
        tuned = f"hybrid-k{best['rrf_k']}-c{best['candidate_k']}"
        if (best["rrf_k"], best["candidate_k"]) != (60, 50):
            results["test"][tuned] = run(
                service("hybrid", best["rrf_k"], best["candidate_k"]), sets["test"],
                rag.min_similarity,
            )  # fmt: skip

    base = results["test"]["dense"]["rows"]
    comparisons = {
        mode: {key: paired(base, r["rows"], key) for key in ("hit@5", "answer@5")}
        for mode, r in results["test"].items() if mode != "dense"
    }  # fmt: skip
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "min_similarity": rag.min_similarity,
        "embed_ms_p50": round(float(np.percentile(embedder.first_call_ms, 50)), 1),
        "tuning_grid_dev": grid,
        "tuned": best,
        "summary": {s: {m: r["summary"] for m, r in modes.items()} for s, modes in results.items()},
        "paired_vs_dense_test": comparisons,
        "per_question": {s: {m: [{k: v for k, v in row.items() if k != "top10"}
                                 | {"top5": row["top10"][:5]} for row in r["rows"]]
                             for m, r in modes.items()} for s, modes in results.items()},
    }  # fmt: skip
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"compare_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_report(report, out)
    return 0


def print_report(report: dict[str, Any], out: Path) -> None:
    cols = ("hit@1", "hit@5", "mrr@10", "recall@5", "precision@5", "ndcg@5", "ndcg@10",
            "answer@5", "gated_answer@5_per_chunk", "gated_answer@5_best", "search_ms_p50")  # fmt: skip  # noqa: E501
    short = ("hit@1", "hit@5", "MRR", "rec@5", "prec@5", "nDCG@5", "nDCG10", "ans@5",
             "g.chunk", "g.best", "ms")  # fmt: skip
    for name in ("test", "dev"):
        print(f"\n== {name} set ==")
        print(f"{'mode':20s} " + " ".join(f"{c:>7s}" for c in short))
        for mode, s in report["summary"][name].items():
            print(f"{mode:20s} " + " ".join(f"{s[c]:7.2f}" for c in cols))
        for mode, s in report["summary"][name].items():
            api, plain = s.get("with_api_name", {}), s.get("without_api_name", {})
            print(f"  {mode:18s} API-name questions n={api.get('n')}: hit@5 {api.get('hit@5')} "
                  f"MRR {api.get('mrr@10')} | others n={plain.get('n')}: hit@5 "
                  f"{plain.get('hit@5')} MRR {plain.get('mrr@10')}")  # fmt: skip
        for mode, s in report["summary"][name].items():
            print(f"  {mode:18s} refused answerable: per-chunk {s['answerable_refused_per_chunk']}"
                  f" best {s['answerable_refused_best']} | out-of-scope refused: per-chunk "
                  f"{s['out_of_scope_refused_per_chunk']} best {s['out_of_scope_refused_best']} | "
                  f"chunks dropped by per-chunk rule {s['chunks_dropped_by_per_chunk_rule']}")  # fmt: skip  # noqa: E501
    print("\nTuning grid (dev): rrf_k x candidate_k -> MRR / answer@5")
    for g in report["tuning_grid_dev"].values():
        print(f"  k={g['rrf_k']:3d} c={g['candidate_k']:3d}  MRR {g['mrr@10']:.3f}  "
              f"hit@5 {g['hit@5']:.3f}  answer@5 {g['answer@5']:.3f}")  # fmt: skip
    print(f"Best on dev: {report['tuned']}")
    print("\nTest set, paired vs dense:")
    for mode, c in report["paired_vs_dense_test"].items():
        print(f"  {mode:20s} " + "  ".join(
            f"{k}: +{len(v['wins'])} {v['wins']} / -{len(v['losses'])} {v['losses']} (p={v['p']})"
            for k, v in c.items()))  # fmt: skip
    t = report["summary"]["test"]
    n = t["dense"]["n"]
    print("\n95% intervals on the test set (hit@5): " + ", ".join(
        f"{m} {s['hit@5']:.2f} {wilson(round(s['hit@5'] * n), n)}" for m, s in t.items()))  # fmt: skip  # noqa: E501
    print(f"Query embedding p50: {report['embed_ms_p50']} ms (same for every mode)")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    raise SystemExit(main())
