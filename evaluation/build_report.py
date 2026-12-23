"""Evaluation report (M15): one JSON with every Phase 1 number, rebuilt from the result files.

    python -m evaluation.build_report

Free: reads the newest retrieval_*, experiments_*, answers_* (all 45 questions) and grades_*
(all 45) files in data/evaluation/results/ plus the configs, and writes
data/evaluation/results/evaluation_report.json. docs/evaluation_report.md is the readable
report written from it; re-run the steps below and this script to reproduce the numbers:

    python -m evaluation.retrieval_eval                      (free)
    python -m evaluation.retrieval_experiments               (free)
    python -m evaluation.generate_answers --max-cost 0.05    (paid, about $0.01)
    python -m evaluation.grade_answers --max-cost 0.30       (paid, about $0.11)
"""

from __future__ import annotations

import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.retrieval_eval import QUESTIONS, RESULTS_DIR, load_questions

OUT = RESULTS_DIR / "evaluation_report.json"


def newest(prefix: str, *, complete: int | None = None, mode: str | None = None) -> Path:
    """Newest result file; with ``complete``, the newest holding that many rows; with
    ``mode``, the newest made with that retrieval mode (files without one are dense)."""
    for path in sorted(RESULTS_DIR.glob(f"{prefix}_*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("answers") or data.get("per_question") or []
        if complete is not None and len(rows) < complete:
            continue
        if mode is None or data.get("retrieval_mode", "dense") == mode:
            return path
    raise SystemExit(f"no complete {prefix}_*.json ({mode or 'any'} mode) in {RESULTS_DIR}")


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "n": len(values),
        "p50": round(float(np.percentile(values, 50)), 1),
        "p95": round(float(np.percentile(values, 95)), 1),
        "max": round(max(values), 1),
        "mean": round(statistics.mean(values), 1),
    }


# Phase 1 and Phase 2 ran on the first 45 questions (40 answerable). A (2026-12-20) made q43
# and q44 answerable and added q46 and q47; the reports below keep each question's type as the
# run recorded it, so they reproduce the published numbers.
PHASE12_QUESTIONS = 45
PHASE12_ANSWERABLE = 40


def as_run(questions: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The question set as a saved run used it: its ids, with the type it recorded."""
    types = {row["id"]: row["type"] for row in rows}
    return [q | {"type": types[q["id"]]} for q in questions if q["id"] in types]


def main() -> int:
    n = PHASE12_QUESTIONS
    files = {
        "retrieval": newest("retrieval"),
        "experiments": newest("experiments"),
        "answers": newest("answers", complete=n, mode="dense"),
        "grades": newest("grades", complete=n, mode="dense"),
    }
    retrieval, experiments = load(files["retrieval"]), load(files["experiments"])
    answers, grades = load(files["answers"]), load(files["grades"])
    rag = load(Path("config/rag.json"))
    embedding = load(Path("config/embedding.json"))

    rows = answers["answers"]
    questions = as_run(load_questions(QUESTIONS), rows)
    generated = [a for a in rows if a.get("usage")]
    timing = {
        stage: stats([a["timings_ms"][stage] for a in rows if stage in a["timings_ms"]])
        for stage in ("embed", "search", "generate", "total")
    }
    tokens = {
        key: stats([a["usage"][key] for a in generated])
        for key in ("input_tokens", "output_tokens")
    }
    costs = [a["usage"]["cost_usd"] for a in generated]
    graded = {g["id"]: g for g in grades["per_question"]}
    answerable = [q for q in questions if q["type"] != "out_of_scope"]
    per_retrieval = {r["id"]: r for r in retrieval["per_question"]}
    summary = retrieval["summary"]["answerable"]

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_files": {k: v.as_posix() for k, v in files.items()},
        "dataset": {
            "questions": n,
            "by_type": {
                t: sum(q["type"] == t for q in questions)
                for t in ("single", "multi", "out_of_scope")
            },  # fmt: skip
            "by_category": {
                c: sum(q["category"] == c for q in answerable)
                for c in sorted({q["category"] for q in answerable})
            },  # fmt: skip
            "ground_truth": "expected pages, reference answer and answer words written by the "
            "assistant from the indexed pages; the user's review is not yet confirmed",
        },
        "configuration": {
            "index_records": retrieval["index_records"],
            "embedding_model": retrieval["embedding_model"],
            "query_instruction": embedding["query_instruction"],
            "retrieval": "dense cosine, ChromaDB HNSW (exact-equal top 10 verified in M6)",
            "top_k": rag["top_k"],
            "min_similarity": rag["min_similarity"],
            "max_context_chars": rag["max_context_chars"],
            "generation_model": answers["model"],
            "max_output_tokens": rag["max_output_tokens"],
            "grader_model": grades["grader_model"],
        },
        "retrieval": {
            **summary,
            "retrieval_failure_rate": round(1 - summary["hit@5"], 3),
            "by_type": retrieval["summary"]["by_type"],
            "by_category": retrieval["summary"]["by_category"],
            "threshold": {k: v for k, v in retrieval["threshold"].items() if k != "table"},
            "experiments": experiments["summary"],
        },
        "answers": {
            **grades["summary"],
            "answer_failure_rate": round(grades["summary"]["incorrect"] / len(answerable), 3),
            "not_fully_correct_rate": round(
                (grades["summary"]["incorrect"] + grades["summary"]["partly"]) / len(answerable),
                3,
            ),
            "status_counts": {
                s: sum(a["status"] == s for a in rows)
                for s in ("answered", "not_covered", "not_found")
            },  # fmt: skip
        },
        "operations": {
            "latency_ms": timing,
            "tokens_per_generated_answer": tokens,
            "openai_calls": len(generated),
            "generation_cost_usd": {
                "total": round(sum(costs), 5),
                "mean": round(statistics.mean(costs), 6) if costs else None,
                "per_1000_questions": round(1000 * statistics.mean(costs), 2) if costs else None,
            },
            "grading_cost_usd": grades["grader_spent_usd"],
        },
        "per_question": [
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "first_expected_rank": per_retrieval[q["id"]]["first_expected_rank"],
                "answer@5": per_retrieval[q["id"]].get("answer@5"),
                "status": graded[q["id"]]["status"],
                "correctness": graded[q["id"]].get("correctness"),
                "faithfulness": graded[q["id"]].get("faithfulness"),
                "context_recall": graded[q["id"]].get("context_recall"),
                "reason": graded[q["id"]].get("correctness_reason"),
            }
            for q in questions
        ],
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ids = {q["id"] for q in answerable}
    oos = {q["id"] for q in questions if q["type"] == "out_of_scope"}
    comparison = phase2(n, ids, oos) | {"generated_at": report["generated_at"]}
    PHASE2_OUT.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved: {PHASE2_OUT}")
    ops = report["operations"]
    print(json.dumps({"latency_ms": ops["latency_ms"], "tokens": ops["tokens_per_generated_answer"],
                      "cost": ops["generation_cost_usd"],
                      "answers": {k: v for k, v in report["answers"].items()
                                  if not isinstance(v, list)}},  # fmt: skip
                     indent=1))  # fmt: skip
    print(f"Saved: {OUT}")
    return 0


PHASE2_OUT = RESULTS_DIR / "phase2_comparison.json"
MODES = ("dense", "bm25", "hybrid")


def phase2(n: int, answerable_ids: set[str], oos_ids: set[str]) -> dict[str, Any]:
    """Dense vs BM25 vs hybrid on the hand-written set: retrieval (compare_*.json), answers
    and grades (answers_* / grades_* per mode). Refusal labels are recomputed with the current
    rule (prompt_builder.is_not_covered), so older runs are scored like new ones."""
    from backend.app.services.prompt_builder import is_not_covered

    compare_file = next(
        path
        for path in sorted(RESULTS_DIR.glob("compare_*.json"), reverse=True)
        if load(path)["summary"]["test"]["dense"]["n"] == PHASE12_ANSWERABLE
    )  # the Phase 2 comparison, not a later one on the expanded index
    compare = load(compare_file)["summary"]["test"]
    out: dict[str, Any] = {"source_files": {"compare": compare_file.as_posix()}, "modes": {}}
    for mode in MODES:
        answers_file = newest("answers", complete=n, mode=mode)
        grades_file = newest("grades", complete=n, mode=mode)
        rows = load(answers_file)["answers"]
        grades = load(grades_file)["summary"]
        out["source_files"][mode] = [answers_file.as_posix(), grades_file.as_posix()]

        def status(a: dict[str, Any]) -> str:
            if a["status"] == "not_found":
                return "not_found"
            return "not_covered" if is_not_covered(a["answer"]) else "answered"

        statuses = {a["id"]: status(a) for a in rows}
        generated = [a for a in rows if a.get("usage")]
        r = compare[mode]
        out["modes"][mode] = {
            "retrieval": {
                k: r[k]
                for k in (
                    "hit@1",
                    "hit@5",
                    "mrr@10",
                    "recall@5",
                    "recall@10",
                    "precision@5",
                    "precision@10",
                    "ndcg@5",
                    "ndcg@10",
                    "answer@5",
                )
            },  # fmt: skip
            "retrieval_ms_p50": r["search_ms_p50"],
            "retrieval_ms_p95": r["search_ms_p95"],
            "answers": {
                k: grades[k]
                for k in (
                    "faithfulness",
                    "answer_relevancy",
                    "context_precision",
                    "context_recall",
                    "correct",
                    "partly",
                    "incorrect",
                    "cites_expected_page",
                    "with_unsupported_claims",
                )
            },  # fmt: skip
            "refused_out_of_scope": f"{sum(statuses[i] != 'answered' for i in oos_ids)}/"
            f"{len(oos_ids)}",
            "wrongly_refused": sorted(i for i in answerable_ids if statuses[i] != "answered"),
            "latency_ms": {
                stage: stats([a["timings_ms"][stage] for a in rows if stage in a["timings_ms"]])
                for stage in ("search", "total")
            },
            "cost_usd_mean": round(statistics.mean(a["usage"]["cost_usd"] for a in generated), 6),
        }
    return out


if __name__ == "__main__":
    raise SystemExit(main())
