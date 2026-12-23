"""Logging setup for ingestion command-line tools.

Plain-text operator logs. (The backend gets structured JSON logs in M8.)
Ingestion handles no secrets; nothing sensitive is logged.
"""

from __future__ import annotations

import io
import logging
import sys


def configure_cli_logging(level: str = "INFO") -> None:
    # Some consoles use a legacy code page. Never crash on characters
    # they cannot display (for example the trademark sign in page titles).
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    # httpx logs every request at INFO; discovery logs one line per page instead.
    # httpx2/httpcore2: the HTTP client of huggingface_hub (model and tokenizer downloads).
    for name in ("httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)
