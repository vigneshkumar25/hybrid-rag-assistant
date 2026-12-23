"""No-RAG baseline: the same model answers without any documentation. PAID: calls OpenAI.

    python -m evaluation.no_rag_baseline --max-cost 0.02
    python -m evaluation.grade_answers --answers <file> --max-cost 0.17

Asks every question in data/evaluation/questions.jsonl to the chatbot's model (config/rag.json)
with a prompt that gives no excerpts: answer from your own knowledge, or say "I don't know".
This shows what retrieval adds over the bare model.

The answers file has the same format as evaluation.generate_answers, so grade_answers can
grade it. Its "chunks" are not what the model saw (it saw none): they are the gold
excerpts, up to GOLD_CHUNKS sections of the expected pages (at most GOLD_TOKENS tokens), ranked
by similarity to the question plus reference answer. So the grader's faithfulness here means
"share of claims supported by the official pages". Context precision and recall do not apply
to this mode and grade_answers leaves them empty.

Spending: stops before the next question once --max-cost (USD) is reached, or at the first
error. Writes data/evaluation/results/answers_<UTC time>_no-rag.json. The key comes from
.env, never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.retrieval_eval import QUESTIONS, RESULTS_DIR, load_questions

CHUNKS = Path("data/processed/chunks.jsonl")
GOLD_CHUNKS = 6
GOLD_TOKENS = 3000
DONT_KNOW = "I don't know"
MAX_OUTPUT_TOKENS = 4000  # no excerpts = longer reasoning; 1200 cut some answers to nothing

INSTRUCTIONS = f"""You are a technical assistant for Tenstorrent TT-Metalium. Answer the \
question from your own knowledge; no documentation is supplied.

Rules:
1. Never invent API names, function signatures, parameters, return values, file names or \
behaviour. If you are not sure of a detail, leave it out.
2. If you do not know the answer, or the question is not about TT-Metalium, begin your reply \
with exactly "{DONT_KNOW}." and then say briefly what you would need.
3. Be concise and technically precise. Use Markdown, with code in fenced code blocks."""

_DONT_KNOW = re.compile(r"^\W*i\s+(?:do\s+not|don['’]t)\s+know\b", re.IGNORECASE)


def gold_excerpts(
    question: dict[str, Any], by_page: dict[str, list[dict[str, Any]]], embedder: Any
) -> list[dict[str, Any]]:
    """The expected pages' sections most similar to the question plus reference answer."""
    candidates = [c for page in question["expected_pages"] for c in by_page.get(page, [])]
    if not candidates:
        return []
    query = embedder.embed_query(f"{question['question']} {question['reference_answer']}")
    vectors = embedder.embed_passages([c["content"] for c in candidates])
    order = np.argsort(-(vectors @ query), kind="stable")
    picked, tokens = [], 0
    for i in order:
        chunk = candidates[int(i)]
        if picked and tokens + chunk["token_count"] > GOLD_TOKENS:
            continue
        picked.append(chunk)
        tokens += chunk["token_count"]
        if len(picked) == GOLD_CHUNKS:
            break
    return [
        {"chunk_id": c["chunk_id"], "label": f"D{n}", "page_title": c["page_title"]}
        for n, c in enumerate(picked, start=1)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", help="comma-separated question ids (default: all)")
    parser.add_argument("--max-cost", type=float, required=True, help="spending cap in USD")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from backend.app.core.config import load_rag_config, load_settings
    from backend.app.services.embedding_service import EmbeddingService
    from backend.app.services.embedding_service import load_config as load_embedding_config
    from backend.app.services.generation_service import (
        GenerationError,
        OpenAIGenerator,
        load_pricing,
    )

    questions = load_questions(args.questions)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        questions = [q for q in questions if q["id"] in wanted]
    by_page: dict[str, list[dict[str, Any]]] = {}
    for line in CHUNKS.read_text(encoding="utf-8").splitlines():
        if line:
            chunk = json.loads(line)
            by_page.setdefault(chunk["page_title"], []).append(chunk)

    settings = load_settings()
    if settings.openai_api_key is None:
        raise SystemExit("OPENAI_API_KEY is not set in .env")
    config = replace(load_rag_config(settings.rag_config), max_output_tokens=MAX_OUTPUT_TOKENS)
    generator = OpenAIGenerator(config, settings.openai_api_key.get_secret_value())
    pricing = load_pricing()
    embedder = EmbeddingService.load(load_embedding_config(settings.embedding_config))

    rows: list[dict[str, Any]] = []
    spent, stopped = 0.0, None
    for question in questions:
        if spent >= args.max_cost:
            stopped = f"spending cap ${args.max_cost:.2f} reached"
            break
        try:
            generation = generator.generate(INSTRUCTIONS, question["question"])
        except GenerationError as exc:
            stopped = f"{question['id']}: generation failed ({exc.kind}): {exc}"
            break
        cost = pricing.cost(
            config.model,
            generation.input_tokens,
            generation.cached_input_tokens,
            generation.output_tokens,
        )
        if cost is None:
            stopped = f"cost unknown for model {config.model}"
            break
        spent += cost
        refused = bool(_DONT_KNOW.match(generation.text))
        rows.append(
            {
                "id": question["id"],
                "type": question["type"],
                "question": question["question"],
                "expected_pages": question["expected_pages"],
                "reference_answer": question["reference_answer"],
                "status": "not_covered" if refused else "answered",
                "answer": generation.text,
                "citations": [],
                "chunks": []
                if question["type"] == "out_of_scope"
                else gold_excerpts(question, by_page, embedder),
                "usage": {
                    "model": generation.model,
                    "input_tokens": generation.input_tokens,
                    "cached_input_tokens": generation.cached_input_tokens,
                    "output_tokens": generation.output_tokens,
                    "reasoning_tokens": generation.reasoning_tokens,
                    "total_tokens": generation.input_tokens + generation.output_tokens,
                    "cost_usd": cost,
                    "pricing_as_of": pricing.as_of,
                },
                "truncated": generation.truncated,
                "timings_ms": {"generate": generation.latency_ms, "total": generation.latency_ms},
            }
        )
        print(f"{question['id']} {rows[-1]['status']:12s} ${spent:.5f} so far")

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": config.model,
        "max_output_tokens": config.max_output_tokens,
        "retrieval_mode": "no-rag",
        "reranker": "",
        "gold_excerpts": {"max_chunks": GOLD_CHUNKS, "max_tokens": GOLD_TOKENS},
        "max_cost_usd": args.max_cost,
        "spent_usd": round(spent, 6),
        "stopped": stopped,
        "answers": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"answers_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_no-rag.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    gold = sum(
        next(c["token_count"] for c in by_page[g["page_title"]] if c["chunk_id"] == g["chunk_id"])
        for r in rows
        for g in r["chunks"]
    )
    note = f", stopped: {stopped}" if stopped else ""
    print(
        f"\n{len(rows)} answered, spent ${spent:.5f}{note}; gold excerpt tokens for grading {gold}"
    )
    print(f"Saved: {out}")
    return 1 if stopped and "failed" in stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
