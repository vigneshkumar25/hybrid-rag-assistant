"""Answer evaluation questions through the real RAG pipeline. PAID: calls OpenAI.

    python -m evaluation.generate_answers --ids q10,q14 --max-cost 0.05

Builds the same runtime as the backend (index, prompt, model, settings from config/ and .env)
and asks each selected question from data/evaluation/questions.jsonl. Spending control:
* stops before the next question once the spend reaches --max-cost (USD, computed from the
  token usage and config/openai_pricing.json), or if a cost cannot be computed;
* stops at the first generation error (wrong model name, no credit, rate limit, ...).
Questions below the similarity threshold are answered "not found" without an OpenAI call.

Writes data/evaluation/results/answers_<UTC time>.json (answers, citations, retrieved chunk
titles and scores, usage). The OpenAI key is read from .env by the backend code, never printed.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.retrieval_eval import QUESTIONS, RESULTS_DIR, load_questions


def record(question: dict[str, Any], result: Any) -> dict[str, Any]:
    data = asdict(result)
    for chunk in data["chunks"]:
        chunk.pop("content", None)  # the text is in the index; keep results small
    return {
        "id": question["id"],
        "type": question["type"],
        "question": question["question"],
        "expected_pages": question["expected_pages"],
        "reference_answer": question["reference_answer"],
        **data,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", help="comma-separated question ids (default: all)")
    parser.add_argument("--max-cost", type=float, required=True, help="spending cap in USD")
    parser.add_argument("--mode", choices=("dense", "bm25", "hybrid"),
                        help="retrieval_mode override (default: config/rag.json)")  # fmt: skip
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from backend.app.core.config import load_settings
    from backend.app.dependencies.rag import build_runtime
    from backend.app.services.generation_service import GenerationError

    questions = load_questions(args.questions)
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        by_id = {q["id"]: q for q in questions}
        questions = [by_id[i] for i in wanted]  # KeyError = unknown id

    overrides = {"retrieval_mode": args.mode} if args.mode else {}
    runtime = build_runtime(load_settings(), **overrides)
    rows: list[dict[str, Any]] = []
    spent, stopped = 0.0, None
    try:
        for question in questions:
            if spent >= args.max_cost:
                stopped = f"spending cap ${args.max_cost:.2f} reached"
                break
            try:
                result = runtime.service.answer(question["question"])
            except GenerationError as exc:
                stopped = f"{question['id']}: generation failed ({exc.kind}): {exc}"
                break
            row = record(question, result)
            rows.append(row)
            usage = row["usage"]
            if usage is not None:
                if usage["cost_usd"] is None:
                    stopped = f"{question['id']}: cost unknown for model {usage['model']}"
                    break
                spent += usage["cost_usd"]
            print(f"{question['id']} {row['status']:12s} ${spent:.5f} so far")
    finally:
        runtime.close()

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": runtime.model,
        "retrieval_mode": runtime.retrieval_mode + ("+rerank" if runtime.reranker else ""),
        "reranker": runtime.reranker,
        "index_records": runtime.index_records,
        "max_cost_usd": args.max_cost,
        "spent_usd": round(spent, 6),
        "stopped": stopped,
        "answers": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    label = runtime.retrieval_mode + ("-rerank" if runtime.reranker else "")
    suffix = f"_{label}" if label != "dense" else ""
    out = args.out_dir / f"answers_{datetime.now(UTC):%Y%m%dT%H%M%SZ}{suffix}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    note = f", stopped: {stopped}" if stopped else ""
    print(f"\n{len(rows)} answered, spent ${spent:.5f}{note}")
    print(f"Saved: {out}")
    return 1 if stopped and "failed" in stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
