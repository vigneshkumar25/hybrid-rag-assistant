"""Small file and hashing helpers shared by the ingestion tools (crawler, parser, ...)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Waits between attempts to replace a file that another process briefly holds open.
REPLACE_RETRY_DELAYS_S = (0.05, 0.1, 0.25, 0.5, 1.0)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str | None:
    try:
        return sha256_digest(path.read_bytes())
    except FileNotFoundError:
        return None


def replace_with_retry(
    source: Path,
    target: Path,
    *,
    replace: Callable[[Path, Path], None] = os.replace,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """``os.replace``, retried briefly on PermissionError.

    On some systems, replacing a file fails with "Access is denied" while
    another process has the target open, typically an antivirus or indexing service
    scanning a file that was just written. Observed in the second real crawl run
    (2026-12-08), when the state file was written twice within milliseconds. These
    locks last milliseconds, so a short retry resolves them. After about 2 seconds the
    error is raised; the previous file is still intact because the replace never ran.
    """
    for delay in (*REPLACE_RETRY_DELAYS_S, None):
        try:
            replace(source, target)
            return
        except PermissionError:
            if delay is None:
                raise
            logger.debug("replace of %s refused; retrying in %.2fs", target, delay)
            sleep(delay)


def atomic_write(path: Path, data: bytes) -> None:
    """Write via a temporary file and rename, so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    replace_with_retry(temporary, path)


def json_bytes(payload: Any) -> bytes:
    """Pretty-printed UTF-8 JSON with a trailing newline (stable, diff-friendly)."""
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
