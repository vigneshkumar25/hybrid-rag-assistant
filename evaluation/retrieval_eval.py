"""Retrieval evaluation (M12): does dense search find the right pages? Free, local only.

    python -m evaluation.retrieval_eval

Searches the index exactly as the backend does (same embedding model, collection and
RetrievalService) for every question in data/evaluation/questions.jsonl, then reports:

* hit@k     share of answerable questions with an expected page among the top k chunks
* MRR@10    mean of 1 / rank of the first chunk from an expected page (0 if none in the top 10)
* recall@5  share of a question's expected pages found in the top 5 (matters for multi-page)
* answer@5  share whose top 5 chunks contain all of the question's answer_terms: a rough check
            that the text the LLM receives holds the answer (flagged ones are read by a person)
* 95% Wilson intervals for the shares: with ~40 questions one question moves a share by 2.5 pts
* threshold sweep: for each min_similarity, how many answerable questions would still reach
  the LLM and how many out-of-scope questions would be refused before any OpenAI call.

A page counts once its chunk appears; ranks are chunk ranks (what the LLM actually receives).
Writes data/evaluation/results/retrieval_<UTC time>.json with every question's top 10.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

QUESTIONS = Path("data/evaluation/questions.jsonl")
RESULTS_DIR = Path("data/evaluation/results")
K_VALUES = (1, 3, 5, 10)


def load_questions(path: Path = QUESTIONS) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion (stays inside 0..1 for small n)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def score_question(question: dict[str, Any], hits: list[Any]) -> dict[str, Any]:
    """Per-question numbers from the ranked hits (each with .metadata.doc_id and .similarity)."""
    expected = set(question["expected_doc_ids"])
    ranked = [
        {
            "rank": hit.rank,
            "chunk_id": hit.chunk_id,
            "doc_id": hit.metadata.doc_id,
            "page_title": hit.metadata.page_title,
            "section": hit.metadata.section_heading,
            "similarity": round(hit.similarity, 4),
            "expected": hit.metadata.doc_id in expected,
        }
        for hit in hits
    ]
    first = next((row["rank"] for row in ranked if row["expected"]), None)
    row: dict[str, Any] = {
        "id": question["id"],
        "type": question["type"],
        "category": question["category"],
        "question": question["question"],
        "expected_pages": question["expected_pages"],
        "best_similarity": ranked[0]["similarity"] if ranked else None,
        "first_expected_rank": first,
        "top10": ranked,
    }
    if expected:
        for k in K_VALUES:
            found = {r["doc_id"] for r in ranked[:k]} & expected
            row[f"hit@{k}"] = int(first is not None and first <= k)
            row[f"recall@{k}"] = len(found) / len(expected)
            row[f"precision@{k}"] = sum(r["expected"] for r in ranked[:k]) / k
            row[f"ndcg@{k}"] = ndcg(ranked[:k], expected)
        row["rr"] = 1 / first if first else 0.0
        top5_text = " ".join(hit.content.lower() for hit in hits[:5])
        missing = [t for t in question.get("answer_terms", []) if t not in top5_text]
        row["answer@5"] = int(not missing)
        row["missing_terms"] = missing
        top8_text = " ".join(hit.content.lower() for hit in hits[:8])
        row["answer@8"] = int(all(t in top8_text for t in question.get("answer_terms", [])))
    return row


def ndcg(ranked: list[dict[str, Any]], expected: set[str]) -> float:
    """Page-level nDCG: gain 1 for the first chunk of each expected page, 0 otherwise.

    Further chunks of an already-found page earn nothing, so filling the top k with one page
    does not score; the ideal ranking puts one chunk of every expected page first."""
    seen: set[str] = set()
    dcg = 0.0
    for i, row in enumerate(ranked, start=1):
        if row["doc_id"] in expected and row["doc_id"] not in seen:
            seen.add(row["doc_id"])
            dcg += 1 / math.log2(i + 1)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(ranked), len(expected)) + 1))
    return dcg / ideal if ideal else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def block(items: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(items)}
        for k in K_VALUES:
            out[f"hit@{k}"] = round(statistics.mean(r[f"hit@{k}"] for r in items), 3)
        out["recall@5"] = round(statistics.mean(r["recall@5"] for r in items), 3)
        for k in (5, 10):
            out[f"recall@{k}"] = round(statistics.mean(r[f"recall@{k}"] for r in items), 3)
            out[f"precision@{k}"] = round(statistics.mean(r[f"precision@{k}"] for r in items), 3)
            out[f"ndcg@{k}"] = round(statistics.mean(r[f"ndcg@{k}"] for r in items), 3)
        out["mrr@10"] = round(statistics.mean(r["rr"] for r in items), 3)
        out["answer@5"] = round(statistics.mean(r["answer@5"] for r in items), 3)
        if all("answer@8" in r for r in items):
            out["answer@8"] = round(statistics.mean(r["answer@8"] for r in items), 3)
        for key in ("hit@1", "hit@5", "answer@5"):
            out[f"{key}_ci95"] = wilson(sum(r[key] for r in items), len(items))
        return out

    answerable = [r for r in rows if r["type"] != "out_of_scope"]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in answerable:
        by_type[r["type"]].append(r)
        by_category[r["category"]].append(r)
    return {
        "answerable": block(answerable),
        "by_type": {name: block(items) for name, items in sorted(by_type.items())},
        "by_category": {name: block(items) for name, items in sorted(by_category.items())},
    }


def share_below(values: list[float], threshold: float) -> float:
    return round(sum(v < threshold for v in values) / max(len(values), 1), 3)


def threshold_sweep(rows: list[dict[str, Any]], questions: list[dict[str, Any]]) -> dict[str, Any]:
    kind = {q["id"]: q.get("oos_kind", "") for q in questions}
    answerable = [r["best_similarity"] for r in rows if r["type"] != "out_of_scope"]
    off_topic = [r["best_similarity"] for r in rows if kind[r["id"]] == "off_topic"]
    near = [r["best_similarity"] for r in rows if kind[r["id"]] == "near_domain"]
    table = []
    for step in range(40, 86):
        t = step / 100
        table.append(
            {
                "threshold": t,
                "answerable_kept": round(sum(s >= t for s in answerable) / len(answerable), 3),
                "off_topic_refused": share_below(off_topic, t),
                "near_domain_refused": share_below(near, t),
            }
        )
    # Highest threshold that still lets every answerable question through to the LLM.
    keep_all = max((r["threshold"] for r in table if r["answerable_kept"] == 1.0), default=None)
    return {
        "answerable_best_similarity": {
            "min": min(answerable),
            "median": round(statistics.median(answerable), 4),
            "max": max(answerable),
        },
        "off_topic_best_similarity": sorted(off_topic),
        "near_domain_best_similarity": sorted(near),
        "highest_threshold_keeping_all_answerable": keep_all,
        "table": table,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the model is cached; no network needed

    from backend.app.core.config import load_rag_config, load_settings
    from backend.app.repositories.chroma_repository import ChromaRepository
    from backend.app.repositories.chroma_repository import load_config as load_store_config
    from backend.app.services.embedding_service import EmbeddingService
    from backend.app.services.embedding_service import load_config as load_embedding_config
    from backend.app.services.retrieval_service import RetrievalService

    settings = load_settings()
    rag_config = load_rag_config(settings.rag_config)
    embedding_config = load_embedding_config(settings.embedding_config)
    questions = load_questions(args.questions)
    with ChromaRepository.open(load_store_config(settings.vector_store_config)) as repository:
        info = repository.check_ready(embedding_config)
        retrieval = RetrievalService(
            EmbeddingService.load(embedding_config), repository, rag_config
        )
        rows = [
            score_question(q, retrieval.retrieve(q["question"], top_k=10).hits) for q in questions
        ]
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "index_records": info.record_count,
        "embedding_model": f"{embedding_config.model_name}@{embedding_config.model_revision[:12]}",
        "current_min_similarity": rag_config.min_similarity,
        "current_top_k": rag_config.top_k,
        "questions": len(questions),
        "summary": summarize(rows),
        "threshold": threshold_sweep(rows, questions),
        "per_question": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"retrieval_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_report(report, out)
    return 0


def print_report(report: dict[str, Any], out: Path) -> None:
    s = report["summary"]
    n, chunks = report["questions"], report["index_records"]
    print(f"\nRetrieval evaluation: {n} questions, {chunks} chunks")
    print(f"{'':22s} {'n':>3s} {'hit@1':>6s} {'hit@3':>6s} {'hit@5':>6s} {'hit@10':>6s} "
          f"{'rec@5':>6s} {'MRR':>6s} {'ans@5':>6s}")  # fmt: skip
    rows = [("ALL answerable", s["answerable"])] + list(s["by_type"].items())
    rows += list(s["by_category"].items())
    for name, b in rows:
        cells = " ".join(f"{b[k]:6.2f}" for k in ("hit@1", "hit@3", "hit@5", "hit@10",
                                                  "recall@5", "mrr@10", "answer@5"))  # fmt: skip
        print(f"{name[:22]:22s} {b['n']:3d} {cells}")
    a = s["answerable"]
    print("95% intervals (all answerable): " + ", ".join(
        f"{k} {a[k]:.2f} [{a[k + '_ci95'][0]:.2f}-{a[k + '_ci95'][1]:.2f}]"
        for k in ("hit@1", "hit@5", "answer@5")))  # fmt: skip
    t = report["threshold"]
    print(f"\nBest similarity, answerable: {t['answerable_best_similarity']}")
    print(f"Best similarity, off-topic: {t['off_topic_best_similarity']}")
    print(f"Best similarity, near-domain (not indexed): {t['near_domain_best_similarity']}")
    keep_all = t["highest_threshold_keeping_all_answerable"]
    current = report["current_min_similarity"]
    print(f"Highest threshold keeping every answerable question: {keep_all} (current {current})")
    flagged = [r for r in report["per_question"] if r["type"] != "out_of_scope"
               and ((r["first_expected_rank"] or 99) > 5 or not r["answer@5"])]  # fmt: skip
    print(f"\nFlagged (expected page not in top 5, or answer words missing): {len(flagged)}")
    for r in flagged:
        top = ", ".join(f"{h['page_title'][:28]} {h['similarity']:.2f}" for h in r["top10"][:3])
        print(f"  {r['id']} page rank {r['first_expected_rank']}, missing {r['missing_terms']}: "
              f"{r['question'][:55]}")  # fmt: skip
        print(f"      top: {top}")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    raise SystemExit(main())
