"""Ask the documentation a question from the command line (end-to-end check, M7).

    python -m backend.app.cli "How do I wait for tiles in a circular buffer?"
    python -m backend.app.cli --top-k 8 --debug "..."

Uses the same services as the API: local embedding model, ChromaDB index, OpenAI for the
answer (OPENAI_API_KEY from .env or the environment). A question that matches nothing in
the index is answered "not found" without calling OpenAI.

Exit codes: 0 answered; 1 OpenAI failed; 2 configuration or index problem, or an invalid
question.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from backend.app.core.config import ConfigError, load_settings
from backend.app.dependencies.rag import build_runtime
from backend.app.repositories.chroma_repository import SearchFilter, VectorStoreError
from backend.app.services.embedding_service import EmbeddingConfigError
from backend.app.services.generation_service import GenerationError
from backend.app.services.rag_service import QuestionError, RagAnswer


def render(result: RagAnswer, *, debug: bool) -> str:
    lines = [result.answer, ""]
    if result.citations:
        lines.append("Sources:")
        lines += [f"  [{c.label}] {c.page_title} - {c.section_heading}\n       {c.url}"
                  for c in result.citations]  # fmt: skip
    usage = result.usage
    if usage:
        cost = "unknown" if usage.cost_usd is None else f"${usage.cost_usd:.5f}"
        lines.append(
            f"\n[{result.status}] {usage.model}: {usage.input_tokens} input + "
            f"{usage.output_tokens} output tokens, about {cost} (prices as of "
            f"{usage.pricing_as_of}); {result.timings_ms.get('total', 0):.0f} ms"
        )
    else:
        lines.append(f"[{result.status}] OpenAI was not called.")
    if result.truncated:
        lines.append("Note: the answer was cut off at max_output_tokens.")
    if debug:
        lines.append(f"\nRetrieved chunks (threshold {result.min_similarity:.2f}):")
        for chunk in result.chunks:
            sent = chunk.label or "not sent"
            lines.append(f"  {chunk.rank}. {chunk.similarity:.3f} {sent:8s} {chunk.chunk_id}")
        lines.append(f"Timings (ms): {result.timings_ms}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the TT-Metalium documentation.")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--category", action="append", default=[], help="filter; repeatable")
    parser.add_argument("--debug", action="store_true", help="show retrieved chunks and scores")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2", "httpcore", "httpcore2", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    try:
        runtime = build_runtime(load_settings())
    except (ConfigError, EmbeddingConfigError, VectorStoreError) as exc:
        print(f"Cannot start: {exc}", file=sys.stderr)
        return 2
    try:
        filters = SearchFilter(categories=tuple(args.category)) if args.category else None
        result = runtime.service.answer(args.question, top_k=args.top_k, filters=filters)
    except (QuestionError, ValueError) as exc:
        print(f"Invalid question or options: {exc}", file=sys.stderr)
        return 2
    except GenerationError as exc:
        print(f"OpenAI failed ({exc.kind}): {exc}", file=sys.stderr)
        return 1
    finally:
        runtime.close()
    print(render(result, debug=args.debug))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
