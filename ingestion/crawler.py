"""Crawler (M2): download the approved documentation pages and keep them up to date.

Input
    data/page_manifest.json       the Gate 1-approved page list (only these URLs are fetched)

Outputs
    data/raw/html/<page path>     raw HTML exactly as served, mirroring the URL path (git-ignored)
    data/raw/crawl_state.json     per-page validators, hashes and outcomes (git-ignored)
    data/page_manifest.json       ``crawl_status`` and ``content_hash`` of each page updated

For each page:

1. If an earlier run stored a copy and that copy is intact, send a conditional GET
   (``If-None-Match`` / ``If-Modified-Since``). HTTP 304 means unchanged and no body is sent.
2. On HTTP 200, check the response (HTML, not redirected), fingerprint the main content
   with the same hash as discovery, and compare it with the stored one. The docs site's
   validators change on every rebuild, so a 200 alone does not mean the content changed.
3. Save the state after every page, so an interrupted run loses nothing.

A failed fetch never deletes the last good copy: the page is marked ``failed``, and
later stages decide what to do. Pages removed from the manifest have their stored copy
deleted. Crawled HTML is untrusted third-party content: it is stored as bytes and only
ever parsed, never executed or rendered. File names come from the approved URL, never
from page content.

Run from the repository root:
    python -m ingestion.crawler            # incremental
    python -m ingestion.crawler --force    # re-download everything
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ingestion.file_utils import atomic_write, file_sha256, json_bytes, sha256_digest, utc_now
from ingestion.html_utils import main_content_hash, parse_html
from ingestion.http_fetcher import (
    DEFAULT_USER_AGENT,
    Fetcher,
    FetcherConfig,
    FetchResult,
    PoliteFetcher,
)
from ingestion.logging_setup import configure_cli_logging
from ingestion.urls import is_in_scope, normalize_url, relative_to_scope

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST = Path("data/page_manifest.json")
DEFAULT_RAW_DIR = Path("data/raw/html")
DEFAULT_STATE = Path("data/raw/crawl_state.json")
STATE_SCHEMA_VERSION = 1

# Each URL path segment must be a plain, portable file name.
_SAFE_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
_RESERVED_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


class ManifestError(ValueError):
    """The manifest cannot be crawled safely. Raised before any request is made."""


class Outcome(StrEnum):
    """What happened to a page in this run."""

    NEW = "new"  # first successful download
    CHANGED = "changed"  # main content differs from the stored copy
    UNCHANGED = "unchanged"  # HTTP 304, or HTTP 200 with the same main-content hash
    FAILED = "failed"


# This run's outcome expressed in the manifest's crawl_status vocabulary
# (ingestion.manifest.CRAWL_STATUS_VALUES).
MANIFEST_STATUS = {
    Outcome.NEW: "crawled",
    Outcome.CHANGED: "crawled",
    Outcome.UNCHANGED: "unchanged",
    Outcome.FAILED: "failed",
}


@dataclass
class PageState:
    """Everything remembered about one page between runs. No page content."""

    url: str
    raw_file: str | None = None  # relative to the raw directory, POSIX separators
    raw_sha256: str | None = None  # integrity check of the stored bytes
    size_bytes: int | None = None
    content_hash: str | None = None  # main-content fingerprint (same as discovery)
    etag: str | None = None
    last_modified: str | None = None
    content_type: str | None = None
    crawl_status: str = "discovered"
    last_outcome: str | None = None
    last_status_code: int | None = None
    last_checked_at: str | None = None
    last_success_at: str | None = None
    last_changed_at: str | None = None
    consecutive_failures: int = 0
    last_error: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PageState:
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass(frozen=True)
class PageResult:
    url: str
    outcome: Outcome
    status_code: int | None
    conditional: bool  # validators were sent
    downloaded_bytes: int
    changed_since_manifest: bool | None = None  # vs the content_hash in the manifest
    detail: str | None = None  # failure reason


@dataclass
class CrawlResult:
    pages: list[PageResult] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    states: dict[str, PageState] = field(default_factory=dict)

    @property
    def failed(self) -> list[PageResult]:
        return [page for page in self.pages if page.outcome is Outcome.FAILED]

    def counts(self) -> dict[str, int]:
        counted = Counter(page.outcome.value for page in self.pages)
        result = {outcome.value: counted.get(outcome.value, 0) for outcome in Outcome}
        result["removed"] = len(self.removed)
        return result


# -- validation -------------------------------------------------------------------


def raw_relative_path(url: str, scope_prefix: str) -> PurePosixPath:
    """Storage path of a page relative to the raw directory, mirroring its URL path.

    Raises ValueError unless ``url`` is a canonical, in-scope page URL whose path
    segments are all plain, portable file names: no ``..``, no empty segments, no
    unusual characters, no reserved device names such as CON or NUL.
    """
    if normalize_url(url) != url or not is_in_scope(url, scope_prefix):
        raise ValueError(f"not a canonical in-scope page URL: {url!r}")
    segments = url[len(scope_prefix) :].split("/")
    for segment in segments:
        if not _SAFE_SEGMENT.fullmatch(segment):
            raise ValueError(f"unsafe path segment {segment!r} in {url!r}")
        if segment.split(".", 1)[0].lower() in _RESERVED_DEVICE_NAMES:
            raise ValueError(f"reserved file name {segment!r} in {url!r}")
    return PurePosixPath(*segments)


def manifest_pages(manifest: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Validate the manifest and return its scope prefix and page entries."""
    scope = manifest.get("scope_prefix")
    if not isinstance(scope, str) or not scope.startswith("https://") or not scope.endswith("/"):
        raise ManifestError("scope_prefix must be an https:// URL prefix ending with '/'")
    pages = manifest.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ManifestError("the manifest lists no pages")
    seen: set[str] = set()
    for position, page in enumerate(pages, start=1):
        url = page.get("url") if isinstance(page, dict) else None
        if not isinstance(url, str):
            raise ManifestError(f"page #{position} has no URL")
        try:
            raw_relative_path(url, scope)
        except ValueError as exc:
            raise ManifestError(f"page #{position}: {exc}") from exc
        if url in seen:
            raise ManifestError(f"page #{position}: duplicate URL {url!r}")
        seen.add(url)
    return scope, pages


# -- state and file I/O -------------------------------------------------------------


def load_state(path: Path) -> dict[str, PageState]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != STATE_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported crawl state schema {data.get('schema_version')!r}")
    return {entry["url"]: PageState.from_dict(entry) for entry in data.get("pages", [])}


def save_state(path: Path, states: Mapping[str, PageState], last_run: Mapping[str, Any]) -> None:
    payload = {
        "schema_version": STATE_SCHEMA_VERSION,
        "last_run": dict(last_run),
        "pages": [asdict(states[url]) for url in sorted(states)],
    }
    atomic_write(path, json_bytes(payload))


def _remove_stored_copy(raw_dir: Path, state: PageState) -> None:
    if state.raw_file is None:
        return
    root = raw_dir.resolve()
    target = (raw_dir / state.raw_file).resolve()
    if not target.is_relative_to(root):
        logger.warning("not deleting %r: outside %s", state.raw_file, raw_dir)
        return
    target.unlink(missing_ok=True)


# -- crawling -------------------------------------------------------------------------


def _response_problem(response: FetchResult, url: str, scope_prefix: str) -> str | None:
    """Why a response cannot be stored as this page, or None if it can."""
    if response.error is not None:
        detail = f": {response.error_detail}" if response.error_detail else ""
        return f"{response.error.value}{detail}"
    if response.status_code != 200:
        return f"unexpected HTTP status {response.status_code}"
    if "html" not in (response.content_type or "").lower():
        return f"not HTML (content-type {response.content_type!r})"
    final = normalize_url(response.final_url)
    if final != url:
        target = relative_to_scope(final or response.final_url, scope_prefix)
        return f"redirected to {target}; review the manifest entry"
    return None


def crawl_page(
    fetcher: Fetcher,
    url: str,
    scope_prefix: str,
    raw_dir: Path,
    previous: PageState | None,
    *,
    force: bool = False,
    now: Callable[[], str] = utc_now,
    manifest_hash: str | None = None,
) -> tuple[PageState, PageResult]:
    """Fetch one page, store it if usable, and return its new state and this run's result."""
    relative = raw_relative_path(url, scope_prefix).as_posix()
    raw_path = raw_dir / relative
    state = replace(previous) if previous is not None else PageState(url=url)
    checked_at = now()
    state.last_checked_at = checked_at

    # Validators are only worth sending if the copy they describe is really on disk.
    has_intact_copy = (
        previous is not None
        and previous.raw_file == relative
        and previous.raw_sha256 is not None
        and file_sha256(raw_path) == previous.raw_sha256
    )
    validators: dict[str, str] = {}
    if has_intact_copy and not force and previous is not None:
        if previous.etag:
            validators["If-None-Match"] = previous.etag
        if previous.last_modified:
            validators["If-Modified-Since"] = previous.last_modified
    conditional = bool(validators)

    response = fetcher.fetch(url, validators or None)
    state.last_status_code = response.status_code

    def changed_since_manifest() -> bool | None:
        return None if manifest_hash is None else state.content_hash != manifest_hash

    def succeed(outcome: Outcome) -> None:
        state.crawl_status = MANIFEST_STATUS[outcome]
        state.last_outcome = outcome.value
        state.last_success_at = checked_at
        state.consecutive_failures = 0
        state.last_error = None
        if outcome is not Outcome.UNCHANGED:
            state.last_changed_at = checked_at

    if conditional and response.error is None and response.status_code == 304:
        state.etag = response.headers.get("etag", state.etag)
        state.last_modified = response.headers.get("last-modified", state.last_modified)
        succeed(Outcome.UNCHANGED)
        return state, PageResult(
            url, Outcome.UNCHANGED, 304, True, 0, changed_since_manifest=changed_since_manifest()
        )

    problem = _response_problem(response, url, scope_prefix)
    new_hash: str | None = None
    if problem is None:
        new_hash = main_content_hash(parse_html(response.content, response.charset))
        if new_hash is None:
            problem = "no main content (div[role=main]) or it is empty"
    if problem is not None or new_hash is None:
        state.crawl_status = MANIFEST_STATUS[Outcome.FAILED]
        state.last_outcome = Outcome.FAILED.value
        state.consecutive_failures += 1
        state.last_error = problem
        return state, PageResult(
            url,
            Outcome.FAILED,
            response.status_code,
            conditional,
            len(response.content),
            detail=problem,
        )

    raw_sha = sha256_digest(response.content)
    if not (has_intact_copy and previous is not None and previous.raw_sha256 == raw_sha):
        atomic_write(raw_path, response.content)

    if previous is None or previous.content_hash is None:
        outcome = Outcome.NEW
    elif previous.content_hash == new_hash:
        outcome = Outcome.UNCHANGED
    else:
        outcome = Outcome.CHANGED

    state.raw_file = relative
    state.raw_sha256 = raw_sha
    state.size_bytes = len(response.content)
    state.content_hash = new_hash
    state.etag = response.headers.get("etag")
    state.last_modified = response.headers.get("last-modified")
    state.content_type = response.content_type
    succeed(outcome)
    return state, PageResult(
        url,
        outcome,
        response.status_code,
        conditional,
        len(response.content),
        changed_since_manifest=changed_since_manifest(),
    )


def _log_page(page: PageResult, scope_prefix: str) -> None:
    relative = relative_to_scope(page.url, scope_prefix)
    if page.outcome is Outcome.FAILED:
        logger.warning("failed    %s (%s)", relative, page.detail)
        return
    logger.info(
        "%-9s %s status=%s conditional=%s bytes=%d",
        page.outcome.value,
        relative,
        page.status_code,
        "yes" if page.conditional else "no",
        page.downloaded_bytes,
    )


def crawl(
    fetcher: Fetcher,
    manifest: Mapping[str, Any],
    raw_dir: Path,
    state_path: Path,
    *,
    force: bool = False,
    now: Callable[[], str] = utc_now,
) -> CrawlResult:
    """Crawl every manifest page in order; the state file is saved after each page."""
    scope, pages = manifest_pages(manifest)  # validates everything before any request
    states = load_state(state_path)
    result = CrawlResult(states=states)
    run_info: dict[str, Any] = {"status": "in_progress", "started_at": now(), "force": force}

    wanted = {page["url"] for page in pages}
    for url in sorted(set(states) - wanted):
        _remove_stored_copy(raw_dir, states.pop(url))
        result.removed.append(url)
        logger.info("removed   %s (no longer in the manifest)", relative_to_scope(url, scope))
    if result.removed:
        save_state(state_path, states, run_info)

    for page in pages:
        url = page["url"]
        state, page_result = crawl_page(
            fetcher,
            url,
            scope,
            raw_dir,
            states.get(url),
            force=force,
            now=now,
            manifest_hash=page.get("content_hash"),
        )
        states[url] = state
        result.pages.append(page_result)
        save_state(state_path, states, run_info)
        _log_page(page_result, scope)

    run_info |= {"status": "complete", "finished_at": now(), "counts": result.counts()}
    save_state(state_path, states, run_info)
    return result


def update_manifest(manifest: Mapping[str, Any], states: Mapping[str, PageState]) -> dict[str, Any]:
    """Copy of the manifest with each page's crawl_status and content_hash from the crawl."""
    updated: dict[str, Any] = copy.deepcopy(dict(manifest))
    for page in updated.get("pages", []):
        state = states.get(page.get("url"))
        if state is None:
            continue
        page["crawl_status"] = state.crawl_status
        if state.content_hash is not None:
            page["content_hash"] = state.content_hash
    return updated


# -- command line ------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    """CLI entry point. ``transport`` replaces the network in tests."""
    parser = argparse.ArgumentParser(
        description="Crawl the approved documentation pages listed in the page manifest."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument(
        "--force", action="store_true", help="ignore stored validators; re-download every page"
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=1.0,
        help="seconds between requests (a larger robots.txt Crawl-delay wins)",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)

    manifest_path: Path = args.manifest
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        scope, _pages = manifest_pages(manifest)
    except (OSError, ValueError) as exc:  # unreadable, not JSON, or ManifestError
        logger.error("invalid manifest %s: %s", manifest_path, exc)
        return 2
    host = urlsplit(scope).hostname
    if host is None:
        logger.error("invalid manifest %s: scope_prefix has no host", manifest_path)
        return 2

    config = FetcherConfig(
        user_agent=DEFAULT_USER_AGENT,
        allowed_hosts=frozenset({host}),
        min_interval_s=args.min_interval,
    )
    started = time.monotonic()
    with PoliteFetcher(config, transport=transport) as fetcher:
        result = crawl(fetcher, manifest, args.raw_dir, args.state, force=args.force)
    elapsed = time.monotonic() - started

    updated = update_manifest(manifest, result.states)
    if updated != manifest:
        atomic_write(manifest_path, json_bytes(updated))
        logger.info("updated crawl_status and content_hash in %s", manifest_path)

    counts = result.counts()
    logger.info(
        "pages=%d new=%d changed=%d unchanged=%d failed=%d removed=%d downloaded=%d bytes (%.0fs)",
        len(result.pages),
        counts["new"],
        counts["changed"],
        counts["unchanged"],
        counts["failed"],
        counts["removed"],
        sum(page.downloaded_bytes for page in result.pages),
        elapsed,
    )
    differing = [page for page in result.pages if page.changed_since_manifest]
    if differing:
        logger.info("%d page(s) differ from the content hash in the manifest", len(differing))
    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
