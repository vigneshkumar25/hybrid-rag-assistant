"""Reranker bake-off: hybrid search alone vs hybrid + a cross-encoder. Free and local.

    python -m evaluation.compare_rerank

Same index, embedding model, questions and metrics as evaluation.compare_retrieval:
* questions.jsonl            hand-written test set (47 questions): the final comparison;
* questions_generated.jsonl  69 model-written questions (dev set): a second, larger check;
* questions_new_pages.jsonl  model-written questions about the pages added in A (--sets new).

Each setup "<model>-<n>" re-scores the top n hybrid chunks and keeps the best 10 (default:
SETUPS; others with --setups minilm-20,gte-40); "<model>-<n>-f<k>" blends the reranker's order
with hybrid's by reciprocal rank fusion (rerank_fusion_k = k). Scores are cached per model, so
blended setups cost no extra model time. Metrics are computed as for the other modes.
Rerank latency is measured per question on this laptop's CPU (p50 / p95).

Writes data/evaluation/results/rerank_<UTC time>.json after every setup, so a stopped run
keeps what it finished. The run also keeps the computer from going to sleep.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from evaluation.compare_retrieval import GENERATED, CachedEmbedder, paired, run
from evaluation.retrieval_eval import QUESTIONS, RESULTS_DIR, load_questions, wilson

QUESTION_SETS = {"test": QUESTIONS, "dev": GENERATED,
                 "new": GENERATED.with_name("questions_new_pages.jsonl")}  # fmt: skip

MODELS = {
    "minilm": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a", 512),  # noqa: E501
    "gte": ("Alibaba-NLP/gte-reranker-modernbert-base", "f7481e6055501a30fb19d090657df9ec1f79ab2c", 1024),  # noqa: E501
}  # fmt: skip
SETUPS = "minilm-20,minilm-40,gte-20"  # gte-40 takes about 13 s per question on this CPU


class CachedReranker:
    """Scores each (question, text) pair once per model."""

    def __init__(self, reranker: Any) -> None:
        self._reranker = reranker
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, question: str, texts: Any) -> list[float]:
        todo = [t for t in dict.fromkeys(texts) if (question, t) not in self._cache]
        for text, value in zip(todo, self._reranker.score(question, todo), strict=True):
            self._cache[(question, text)] = value
        return [self._cache[(question, t)] for t in texts]


class Timed:
    """Records the rerank time of every retrieval."""

    def __init__(self, service: Any) -> None:
        self.service = service
        self.rerank_ms: list[float] = []

    def retrieve(self, question: str, top_k: int) -> Any:
        result = self.service.retrieve(question, top_k=top_k)
        self.rerank_ms.append(result.rerank_ms)
        return result


def keep_awake() -> None:
    if sys.platform == "win32":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED until the process ends
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setups", default=SETUPS, help="comma-separated <model>-<candidates>")
    parser.add_argument("--sets", default="test,dev", help=f"from {', '.join(QUESTION_SETS)}")
    args = parser.parse_args(argv)
    setups = []
    for spec in args.setups.split(","):
        name, pool, *fuse = spec.strip().split("-")
        setups.append((name, int(pool), int(fuse[0].removeprefix("f")) if fuse else 0))
    unknown = sorted({name for name, _, _ in setups} - set(MODELS))
    if unknown:
        parser.error(f"unknown model(s): {', '.join(unknown)}; known: {', '.join(MODELS)}")
    keep_awake()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from backend.app.core.config import load_rag_config, load_settings
    from backend.app.repositories.chroma_repository import ChromaRepository
    from backend.app.repositories.chroma_repository import load_config as load_store_config
    from backend.app.services.embedding_service import EmbeddingService
    from backend.app.services.embedding_service import load_config as load_embedding_config
    from backend.app.services.rerank_service import CrossEncoderReranker, RerankerConfig
    from backend.app.services.retrieval_service import RetrievalService
    from backend.app.services.sparse_retrieval import SparseIndex

    settings = load_settings()
    rag = replace(load_rag_config(settings.rag_config), retrieval_mode="hybrid")
    embedding_config = load_embedding_config(settings.embedding_config)
    names = [name.strip() for name in args.sets.split(",")]
    sets = {name: load_questions(QUESTION_SETS[name]) for name in names}
    results: dict[str, Any] = {name: {} for name in names}
    latency: dict[str, Any] = {}
    out = RESULTS_DIR / f"rerank_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    with ChromaRepository.open(load_store_config(settings.vector_store_config)) as repository:
        repository.check_ready(embedding_config)
        sparse = SparseIndex(repository.corpus())
        embedder = CachedEmbedder(EmbeddingService.load(embedding_config))
        for name, questions in sets.items():
            base = RetrievalService(embedder, repository, rag, sparse)
            results[name]["hybrid"] = run(base, questions, rag.min_similarity)
        loaded: dict[str, Any] = {}
        for short, pool, fuse in setups:
            if short not in loaded:
                model, revision, max_length = MODELS[short]
                loaded[short] = CrossEncoderReranker.load(
                    RerankerConfig(model, revision, max_length, batch_size=16, device="cpu")
                )
                loaded[short].score("warm up", ["first call loads kernels"])
                loaded[short] = CachedReranker(loaded[short])
            reranker = loaded[short]
            label = f"hybrid+{short}-{pool}" + (f"-f{fuse}" if fuse else "")
            cfg = replace(rag, rerank_candidates=pool, rerank_fusion_k=fuse)
            times: list[float] = []
            for name, questions in sets.items():
                timed = Timed(RetrievalService(embedder, repository, cfg, sparse, reranker))
                results[name][label] = run(timed, questions, rag.min_similarity)
                times += timed.rerank_ms
            latency[label] = {
                "p50": round(float(np.percentile(times, 50)), 1),
                "p95": round(float(np.percentile(times, 95)), 1),
            }
            print(f"{label}: done, rerank p50 {latency[label]['p50']} ms", flush=True)
            save(out, rag.min_similarity, results, latency)
    report = save(out, rag.min_similarity, results, latency)
    print_report(report, out)
    return 0


def save(out: Any, threshold: float, results: dict[str, Any], latency: dict[str, Any]) -> Any:
    base_rows = results["test"]["hybrid"]["rows"]
    comparisons = {
        label: {key: paired(base_rows, r["rows"], key) for key in ("hit@5", "answer@5")}
        for label, r in results["test"].items() if label != "hybrid"
    }  # fmt: skip
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": {k: {"name": m, "revision": r, "max_length": n} for k, (m, r, n) in MODELS.items()},  # noqa: E501
        "min_similarity": threshold,
        "rerank_latency_ms": latency,
        "summary": {s: {m: r["summary"] for m, r in modes.items()} for s, modes in results.items()},
        "paired_vs_hybrid_test": comparisons,
        "per_question": {s: {m: [{k: v for k, v in row.items() if k != "top10"}
                                 | {"top5": row["top10"][:5]} for row in r["rows"]]
                             for m, r in modes.items()} for s, modes in results.items()},
    }  # fmt: skip
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def print_report(report: dict[str, Any], out: Any) -> None:
    latency, comparisons = report["rerank_latency_ms"], report["paired_vs_hybrid_test"]

    cols = ("hit@1", "hit@3", "hit@5", "mrr@10", "recall@5", "precision@5", "ndcg@5",
            "answer@5", "gated_answer@5_per_chunk")  # fmt: skip
    for name in report["summary"]:
        print(f"\n== {name} set ==")
        print(f"{'setup':18s} " + " ".join(f"{c[:8]:>8s}" for c in cols) + "  rerank ms p50/p95")
        for label, s in report["summary"][name].items():
            lat = latency.get(label, {"p50": 0, "p95": 0})
            print(f"{label:18s} " + " ".join(f"{s[c]:8.2f}" for c in cols)
                  + f"  {lat['p50']:.0f}/{lat['p95']:.0f}")  # fmt: skip
        for label, s in report["summary"][name].items():
            api, plain = s.get("with_api_name", {}), s.get("without_api_name", {})
            print(f"  {label:16s} API-name n={api.get('n')}: hit@5 {api.get('hit@5')} MRR "
                  f"{api.get('mrr@10')} | others n={plain.get('n')}: hit@5 {plain.get('hit@5')} "
                  f"MRR {plain.get('mrr@10')} | refused answerable "
                  f"{s['answerable_refused_per_chunk']}")  # fmt: skip
    print("\nTest set, paired vs hybrid:")
    for label, c in comparisons.items():
        print(f"  {label:18s} " + "  ".join(
            f"{k}: +{len(v['wins'])} {v['wins']} / -{len(v['losses'])} {v['losses']} (p={v['p']})"
            for k, v in c.items()))  # fmt: skip
    t = report["summary"]["test"]
    n = t["hybrid"]["n"]
    print("95% intervals (test hit@5): " + ", ".join(
        f"{m} {s['hit@5']:.2f} {wilson(round(s['hit@5'] * n), n)}" for m, s in t.items()))  # fmt: skip  # noqa: E501
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    raise SystemExit(main())
