"""Run the ingestion steps in order (M6): crawl, parse, chunk, embed, index.

Each step is the same command that can be run on its own (``python -m ingestion.<module>``)
with its default paths, so the pipeline adds no behaviour of its own. Every step is
incremental: with unchanged inputs a re-run downloads only validators (HTTP 304), embeds
nothing and writes nothing to the index.

Not included: discovery and manifest. Choosing the pages is a reviewed decision (Gate 1);
the pipeline starts from the approved ``data/page_manifest.json``.

Run from the repository root:

    python -m ingestion.pipeline                    # all steps; the crawl needs the network
    python -m ingestion.pipeline --start-at parse   # offline, from the stored raw HTML
    python -m ingestion.pipeline --stop-after embed

The pipeline stops at the first step that does not exit with 0 and returns that step's exit
code, so later steps never run on partial input. In particular, if any page fails to
download, the index keeps its previous, complete state.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Mapping, Sequence

from ingestion import chunker, crawler, embedder, indexer, parser
from ingestion.logging_setup import configure_cli_logging

logger = logging.getLogger(__name__)

Runner = Callable[[Sequence[str]], int]

STEPS: dict[str, Runner] = {
    "crawl": crawler.main,
    "parse": parser.main,
    "chunk": chunker.main,
    "embed": embedder.main,
    "index": indexer.main,
}


def main(argv: Sequence[str] | None = None, *, runners: Mapping[str, Runner] | None = None) -> int:
    """``runners`` replaces steps by name (tests)."""
    names = list(STEPS)
    arguments = argparse.ArgumentParser(description="Run the ingestion steps in order.")
    arguments.add_argument("--start-at", choices=names, default=names[0])
    arguments.add_argument("--stop-after", choices=names, default=names[-1])
    arguments.add_argument("--log-level", default="INFO")
    args = arguments.parse_args(argv)
    configure_cli_logging(args.log_level)

    first, last = names.index(args.start_at), names.index(args.stop_after)
    if first > last:
        logger.error("--start-at %s comes after --stop-after %s", args.start_at, args.stop_after)
        return 2
    steps = {**STEPS, **(runners or {})}
    selected = names[first : last + 1]
    logger.info("pipeline: %s", " -> ".join(selected))
    started = time.perf_counter()
    for name in selected:
        logger.info("step %s: starting", name)
        step_started = time.perf_counter()
        code = steps[name](["--log-level", args.log_level])
        seconds = time.perf_counter() - step_started
        if code != 0:
            logger.error(
                "step %s failed (exit %d) after %.1f s; later steps were not run",
                name,
                code,
                seconds,
            )
            return code
        logger.info("step %s: done in %.1f s", name, seconds)
    logger.info("pipeline complete in %.1f s", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
