"""Search scores of every mode on today's index and question sets. Free, local.

    python -m evaluation.final_search_eval

Modes: dense (ChromaDB only), bm25 (keyword only), hybrid (both, RRF k=60), and hybrid +
reranker exactly as config/rag.json ships it (MiniLM-L6, 20 candidates, blended k=60).
Question sets: test (hand-written, 62), dev (69 generated, original pages), new (149
generated, pages added in A). Scores are over answerable questions; refusals use the 0.60
gate on the 5 chunks the LLM would receive.

Writes data/evaluation/results/final_search_<UTC time>.json.
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from evaluation.compare_rerank import QUESTION_SETS, Timed, keep_awake
from evaluation.compare_retrieval import CachedEmbedder, run
from evaluation.retrieval_eval import RESULTS_DIR, load_questions, wilson

KEYS = ("hit@1", "hit@5", "mrr@10", "recall@5", "ndcg@5", "answer@5")


def main() -> int:
    keep_awake()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from backend.app.core.config import load_rag_config, load_settings
    from backend.app.repositories.chroma_repository import ChromaRepository
    from backend.app.repositories.chroma_repository import load_config as load_store_config
    from backend.app.services.embedding_service import EmbeddingService
    from backend.app.services.embedding_service import load_config as load_embedding_config
    from backend.app.services.rerank_service import CrossEncoderReranker
    from backend.app.services.rerank_service import load_config as load_reranker_config
    from backend.app.services.retrieval_service import RetrievalService
    from backend.app.services.sparse_retrieval import SparseIndex

    settings = load_settings()
    shipped = load_rag_config(settings.rag_config)
    embedding_config = load_embedding_config(settings.embedding_config)
    sets = {name: load_questions(path) for name, path in QUESTION_SETS.items()}
    results: dict[str, Any] = {}
    with ChromaRepository.open(load_store_config(settings.vector_store_config)) as repository:
        repository.check_ready(embedding_config)
        sparse = SparseIndex(repository.corpus())
        embedder = CachedEmbedder(EmbeddingService.load(embedding_config))
        reranker = CrossEncoderReranker.load(load_reranker_config(settings.reranker_config))
        modes = {
            "dense": (replace(shipped, retrieval_mode="dense", rerank_candidates=0), None),
            "bm25": (replace(shipped, retrieval_mode="bm25", rerank_candidates=0), None),
            "hybrid": (replace(shipped, retrieval_mode="hybrid", rerank_candidates=0), None),
            "hybrid+reranker (shipped)": (shipped, reranker),
        }
        for label, (config, model) in modes.items():
            results[label] = {}
            for name, questions in sets.items():
                timed = Timed(RetrievalService(embedder, repository, config, sparse, model))
                results[label][name] = run(timed, questions, shipped.min_similarity)
                results[label][name]["rerank_ms_p50"] = (
                    round(statistics.median(timed.rerank_ms), 1) if model else 0.0
                )
            print(f"{label}: done", flush=True)

    def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
        rows = [r for r in rows if r["type"] != "out_of_scope"]
        out = {k: round(statistics.mean(r["rr" if k == "mrr@10" else k] for r in rows), 3)
               for k in KEYS}  # fmt: skip
        return out | {
            "n": len(rows),
            "hit@5_ci95": wilson(sum(r["hit@5"] for r in rows), len(rows)),
        }

    table = {
        label: {
            name: score(r["rows"])
            | {
                "search_ms_p50": r["summary"]["search_ms_p50"],
                "rerank_ms_p50": r["rerank_ms_p50"],
                "answerable_refused": r["summary"]["answerable_refused_per_chunk"],
                "out_of_scope_refused": r["summary"]["out_of_scope_refused_per_chunk"],
            }
            for name, r in by_set.items()
        }
        for label, by_set in results.items()
    }
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "shipped_config": shipped.to_dict(),
        "table": table,
        "per_question": {label: {name: [{k: v for k, v in row.items() if k != "top10"}
                                        | {"top5": row["top10"][:5]} for row in r["rows"]]
                                 for name, r in by_set.items()}
                         for label, by_set in results.items()},
    }  # fmt: skip
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"final_search_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in sets:
        print(f"\n== {name} set ==  " + "  ".join(f"{k:>9s}" for k in KEYS) + "   ms")
        for label, t in table.items():
            s = t[name]
            ms = s["search_ms_p50"] + s["rerank_ms_p50"]
            print(f"{label:26s} n={s['n']:3d} " + "  ".join(f"{s[k]:9.3f}" for k in KEYS)
                  + f"  {ms:6.0f}  hit@5 CI {s['hit@5_ci95']}")  # fmt: skip
    print("\nRefusals (test set):")
    for label, t in table.items():
        print(f"  {label:26s} answerable refused {t['test']['answerable_refused']} | "
              f"out of scope refused {t['test']['out_of_scope_refused']}")  # fmt: skip
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
