"""Search improvement experiments (2026-12-22, steps 1-2 of the improvement plan). Free, local.

    python -m evaluation.improve_search

Every variant runs the chatbot's own RetrievalService with today's settings (hybrid, MiniLM
reranker over 20 candidates, blended with k = 60) and changes one thing at a time:
* stopwords: all  = today's BM25 stopword list;
             api  = keep stopwords that are part of an API name (where, and, or, not ...);
             none = no stopwords at all.
* pool:      fused = reranker sees the fused top 20 (today);
             union = reranker sees the top 10 of each search.
* embedding: small = bge-small-en-v1.5 (today's index, ChromaDB);
             base  = bge-base-en-v1.5, 768-d, embedded here in memory (the index is untouched).

Question sets: dev (69) + new (149) generated questions are used to choose; the hand-written
test set (62) only confirms. Also reports the similarity of off-topic questions per model,
because the 0.60 gate was calibrated for bge-small.

Writes data/evaluation/results/improve_<UTC time>.json.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from evaluation.compare_rerank import QUESTION_SETS, CachedReranker, keep_awake
from evaluation.compare_retrieval import CachedEmbedder, paired, run
from evaluation.retrieval_eval import RESULTS_DIR, load_questions

BASE = ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", 768)
VARIANTS = [  # (embedding, stopwords, pool)
    ("small", "all", "fused"), ("small", "api", "fused"), ("small", "none", "fused"),
    ("small", "all", "union"), ("small", "api", "union"), ("small", "none", "union"),
    ("base", "all", "fused"), ("base", "api", "fused"), ("base", "all", "union"),
    ("base", "api", "union"),
]  # fmt: skip
KEYS = ("hit@1", "hit@5", "mrr@10", "answer@5", "answer@8")


class NumpySearch:
    """Exact cosine search over a Corpus's vectors (same interface as ChromaRepository)."""

    def __init__(self, corpus: Any) -> None:
        self.corpus = corpus

    def search(self, vector: Any, top_k: int, filters: Any = None) -> list[Any]:
        from backend.app.repositories.chroma_repository import SearchHit

        sims = self.corpus.vectors @ np.asarray(vector, dtype=np.float32)
        rows = [i for i in np.argsort(-sims) if self.corpus.matches(int(i), filters)][:top_k]
        return [
            SearchHit(rank=r, chunk_id=self.corpus.ids[i], content=self.corpus.contents[i],
                      metadata=self.corpus.metadata[i], distance=1.0 - float(sims[i]),
                      similarity=float(sims[i]))
            for r, i in enumerate(rows, start=1)
        ]  # fmt: skip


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
    from backend.app.services.sparse_retrieval import STOPWORDS, SparseIndex, api_name_words

    settings = load_settings()
    rag = load_rag_config(settings.rag_config)
    small_config = load_embedding_config(settings.embedding_config)
    sets = {name: load_questions(path) for name, path in QUESTION_SETS.items()}
    reranker = CachedReranker(CrossEncoderReranker.load(load_reranker_config()))
    results: dict[str, Any] = {}
    gate: dict[str, Any] = {}
    with ChromaRepository.open(load_store_config(settings.vector_store_config)) as repository:
        repository.check_ready(small_config)
        small = repository.corpus()
        engines: dict[str, Any] = {
            "small": (small, repository, CachedEmbedder(EmbeddingService.load(small_config)))
        }
        if any(v[0] == "base" for v in VARIANTS):
            name, revision, dim = BASE
            base_config = replace(small_config, model_name=name, model_revision=revision,
                                  dimension=dim)  # fmt: skip
            base_service = EmbeddingService.load(base_config)
            vectors = np.asarray(base_service.embed_passages(list(small.contents)), np.float32)
            base = replace(small, vectors=vectors)
            engines["base"] = (base, NumpySearch(base), CachedEmbedder(base_service))
            print(f"bge-base: embedded {len(base.ids)} chunks", flush=True)
        stop_sets = {"all": STOPWORDS, "api": STOPWORDS - api_name_words(small),
                     "none": frozenset()}  # fmt: skip
        print("kept as API words:", sorted(STOPWORDS - stop_sets["api"]), flush=True)
        for embedding, stopwords, pool in VARIANTS:
            corpus, search, embedder = engines[embedding]
            sparse = SparseIndex(corpus, stop_sets[stopwords])
            service = RetrievalService(
                embedder, search, replace(rag, rerank_pool=pool), sparse, reranker
            )
            label = f"{embedding}/{stopwords}/{pool}"
            results[label] = {n: run(service, qs, rag.min_similarity) for n, qs in sets.items()}
            print(f"{label}: done", flush=True)
            if embedding not in gate:
                rows = results[label]["test"]["rows"]
                gate[embedding] = {
                    "out_of_scope_best": {r["id"]: r["best_similarity"] for r in rows
                                          if r["type"] == "out_of_scope"},
                    "answerable_best_min": min(r["best_similarity"] for r in rows
                                               if r["type"] != "out_of_scope"),
                }  # fmt: skip

    def score(rows: list[dict[str, Any]], ids: Any = None) -> dict[str, float]:
        rows = [r for r in rows if r["type"] != "out_of_scope" and (ids is None or ids(r["id"]))]
        return {k: round(statistics.mean(r[k if k != "mrr@10" else "rr"] for r in rows), 3)
                for k in KEYS} | {"n": len(rows)}  # fmt: skip

    new_ids = {f"q{i}" for i in range(48, 63)}
    table = {}
    for label, by_set in results.items():
        tune = by_set["dev"]["rows"] + by_set["new"]["rows"]
        table[label] = {
            "tune (dev+new)": score(tune),
            "test": score(by_set["test"]["rows"]),
            "test q01-q47": score(by_set["test"]["rows"], lambda i: i not in new_ids),
            "test q48-q62": score(by_set["test"]["rows"], lambda i: i in new_ids),
            "refused": {
                "answerable": by_set["test"]["summary"]["answerable_refused_per_chunk"],
                "out_of_scope": by_set["test"]["summary"]["out_of_scope_refused_per_chunk"],
            },
        }
    today = "small/all/fused"
    comparisons = {
        label: {
            name: {key: paired(results[today][name]["rows"], by_set[name]["rows"], key)
                   for key in ("hit@5", "answer@5")}
            for name in ("test", "dev", "new")
        }
        for label, by_set in results.items() if label != today
    }  # fmt: skip
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": {"rag": rag.to_dict(), "bge_base": BASE},
        "table": table,
        "paired_vs_today": comparisons,
        "gate_similarity": gate,
        "per_question": {label: {name: [{k: v for k, v in row.items() if k != "top10"}
                                        | {"top5": row["top10"][:5]} for row in r["rows"]]
                                 for name, r in by_set.items()}
                         for label, by_set in results.items()},
    }  # fmt: skip
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"improve_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for group in ("tune (dev+new)", "test", "test q01-q47", "test q48-q62"):
        print(f"\n== {group} ==  " + "  ".join(f"{k:>8s}" for k in KEYS))
        for label, t in table.items():
            print(f"{label:18s} n={t[group]['n']:3d} " + "  ".join(
                f"{t[group][k]:8.3f}" for k in KEYS))  # fmt: skip
    print("\nRefusals on the test set (gate 0.60):")
    for label, t in table.items():
        print(f"  {label:18s} answerable refused {t['refused']['answerable']} | "
              f"out of scope refused {t['refused']['out_of_scope']}")  # fmt: skip
    print("\nSimilarity of off-topic questions per model:", json.dumps(gate))
    print("\nPaired vs today (small/all/fused), answer@5 wins / losses:")
    for label, c in comparisons.items():
        print(f"  {label:18s} " + "  ".join(
            f"{name}: +{len(v['answer@5']['wins'])}/-{len(v['answer@5']['losses'])} "
            f"(p={v['answer@5']['p']})" for name, v in c.items()))  # fmt: skip
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
