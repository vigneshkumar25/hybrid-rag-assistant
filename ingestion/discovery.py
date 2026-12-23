"""Documentation discovery (M1): find out which pages exist before anything is ingested.

Breadth-first walk from seed URLs, following links found in the main content and
the left navigation only (never the site-wide top bar or footer), restricted to a
URL scope prefix. Each page is fetched once, politely, and summarized with metrics
that support manual page selection.

Page text is NOT stored: only metadata, metrics and a content hash. Full crawling
happens in M2, and only for pages approved in the manifest.

Run from the repository root:
    python -m ingestion.discovery --out data/discovery/inventory.json
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from ingestion.file_utils import atomic_write, json_bytes
from ingestion.html_utils import (
    SIDEBAR_SELECTOR,
    api_function_names,
    breadcrumbs,
    content_hash,
    normalized_text,
    page_title,
    parse_html,
    remove_headerlinks,
    select_main_content,
)
from ingestion.http_fetcher import DEFAULT_USER_AGENT, Fetcher, FetcherConfig, PoliteFetcher
from ingestion.logging_setup import configure_cli_logging
from ingestion.urls import is_in_scope, normalize_url, relative_to_scope

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)

DOCS_SCOPE = "https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/"
DEFAULT_SEEDS = (
    DOCS_SCOPE + "tt_metal/apis/index.html",  # the URL given in the project brief
    DOCS_SCOPE + "index.html",  # TT-Metalium root: reaches Getting Started, Programming Model
)
DEFAULT_OUTPUT = Path("data/discovery/inventory.json")
DEFAULT_MAX_PAGES = 600

# A page is navigation-only (an index of links, not content) if it has no API
# signatures and no code, AND it is either tiny or mostly link text. Short API
# pages are common on this site (one function per page), so size alone never
# makes a page with a signature "navigation".
NAVIGATION_MAX_CHARS = 300
NAVIGATION_MIN_LINK_RATIO = 0.6


@dataclass
class PageMetrics:
    title: str | None
    breadcrumbs: list[str]
    canonical_url: str | None
    content_chars: int
    word_count: int
    heading_count: int
    code_block_count: int
    table_count: int
    api_signature_count: int
    api_names: list[str]
    param_list_count: int
    admonition_count: int
    link_text_ratio: float
    is_navigation_page: bool
    content_hash: str | None
    in_scope_link_count: int


@dataclass
class PageRecord:
    url: str
    depth: int
    discovered_from: str | None
    final_url: str | None = None
    status_code: int | None = None
    error: str | None = None
    etag: str | None = None
    last_modified: str | None = None
    metrics: PageMetrics | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.status_code == 200 and self.metrics is not None


@dataclass
class DiscoveryResult:
    scope_prefix: str
    seeds: list[str]
    pages: list[PageRecord]
    redirects: list[tuple[str, str]]
    pending_urls: list[str]

    @property
    def truncated(self) -> bool:
        return bool(self.pending_urls)

    def ok_pages(self) -> list[tuple[PageRecord, PageMetrics]]:
        pairs: list[tuple[PageRecord, PageMetrics]] = []
        for page in self.pages:
            if page.ok and page.metrics is not None:
                pairs.append((page, page.metrics))
        return pairs

    def failures(self) -> list[PageRecord]:
        return [page for page in self.pages if not page.ok]

    def duplicate_groups(self) -> list[dict[str, Any]]:
        by_hash: dict[str, list[str]] = {}
        for page, metrics in self.ok_pages():
            if metrics.content_hash:
                by_hash.setdefault(metrics.content_hash, []).append(page.url)
        return [
            {"content_hash": digest, "urls": sorted(urls)}
            for digest, urls in sorted(by_hash.items())
            if len(urls) > 1
        ]

    def to_dict(self, *, generated_at: str, run_info: dict[str, Any]) -> dict[str, Any]:
        ok = self.ok_pages()
        content = [(p, m) for p, m in ok if not m.is_navigation_page]
        failures = self.failures()
        return {
            "schema_version": 1,
            "generated_at": generated_at,
            "scope_prefix": self.scope_prefix,
            "seeds": self.seeds,
            "run": run_info,
            "stats": {
                "pages_fetched": len(self.pages),
                "ok": len(ok),
                "failed": len(failures),
                "navigation_pages": len(ok) - len(content),
                "content_pages": len(content),
                "content_chars_all_pages": sum(m.content_chars for _, m in ok),
                "content_chars_content_pages": sum(m.content_chars for _, m in content),
                "truncated": self.truncated,
                "pending_url_count": len(self.pending_urls),
            },
            "duplicates": self.duplicate_groups(),
            "redirects": [{"url": url, "final_url": final} for url, final in self.redirects],
            "failures": [
                {"url": p.url, "status_code": p.status_code, "error": p.error} for p in failures
            ],
            "pending_urls": self.pending_urls,
            "pages": [asdict(page) for page in sorted(self.pages, key=lambda p: p.url)],
        }


def extract_links(soup: BeautifulSoup, page_url: str, scope_prefix: str) -> list[str]:
    """In-scope page links from the main content and left navigation, in document order."""
    areas = (select_main_content(soup), soup.select_one(SIDEBAR_SELECTOR))
    links: list[str] = []
    for area in areas:
        if area is None:
            continue
        for anchor in area.select("a[href]"):
            href = anchor.get("href")
            if not isinstance(href, str):
                continue
            url = normalize_url(href, page_url)
            if url is not None and is_in_scope(url, scope_prefix) and url not in links:
                links.append(url)
    return links


def analyze_page(
    soup: BeautifulSoup, page_url: str, scope_prefix: str
) -> tuple[PageMetrics, list[str]]:
    """Summarize one parsed page and return its in-scope links."""
    links = extract_links(soup, page_url, scope_prefix)
    main = select_main_content(soup)
    if main is not None:
        remove_headerlinks(main)
    text = normalized_text(main) if main is not None else ""
    content_chars = len(text)

    link_chars = sum(len(normalized_text(a)) for a in main.select("a")) if main else 0
    link_ratio = round(link_chars / content_chars, 3) if content_chars else 0.0
    signatures = len(main.select("dt.sig-object")) if main else 0
    code_blocks = len(main.select("pre")) if main else 0
    is_navigation = (
        signatures == 0
        and code_blocks == 0
        and (content_chars < NAVIGATION_MAX_CHARS or link_ratio >= NAVIGATION_MIN_LINK_RATIO)
    )

    canonical_tag = soup.select_one("link[rel=canonical]")
    canonical_href = canonical_tag.get("href") if canonical_tag is not None else None
    canonical_url = (
        normalize_url(canonical_href, page_url) if isinstance(canonical_href, str) else None
    )

    metrics = PageMetrics(
        title=page_title(soup, main),
        breadcrumbs=breadcrumbs(soup),
        canonical_url=canonical_url,
        content_chars=content_chars,
        word_count=len(text.split()),
        heading_count=len(main.select("h1, h2, h3, h4, h5, h6")) if main else 0,
        code_block_count=code_blocks,
        table_count=len(main.select("table")) if main else 0,
        api_signature_count=signatures,
        api_names=api_function_names(main) if main else [],
        param_list_count=len(main.select("div.tt-api-param-list")) if main else 0,
        admonition_count=len(main.select("div.admonition")) if main else 0,
        link_text_ratio=link_ratio,
        is_navigation_page=is_navigation,
        content_hash=content_hash(text) if text else None,
        in_scope_link_count=len(links),
    )
    return metrics, links


def discover(
    fetcher: Fetcher,
    seeds: Sequence[str],
    scope_prefix: str,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> DiscoveryResult:
    """Breadth-first discovery of in-scope documentation pages."""
    if max_pages < 1:
        raise ValueError("max_pages must be >= 1")

    queue: deque[tuple[str, int, str | None]] = deque()
    seen: set[str] = set()
    normalized_seeds: list[str] = []
    for seed in seeds:
        url = normalize_url(seed)
        if url is None or not is_in_scope(url, scope_prefix):
            raise ValueError(f"seed {seed!r} is not an in-scope HTML page under {scope_prefix!r}")
        if url not in seen:
            seen.add(url)
            normalized_seeds.append(url)
            queue.append((url, 0, None))

    pages: list[PageRecord] = []
    redirects: list[tuple[str, str]] = []
    while queue and len(pages) < max_pages:
        url, depth, parent = queue.popleft()
        record = PageRecord(url=url, depth=depth, discovered_from=parent)
        pages.append(record)
        result = fetcher.fetch(url)
        record.status_code = result.status_code
        record.final_url = result.final_url
        record.etag = result.headers.get("etag")
        record.last_modified = result.headers.get("last-modified")
        rel = relative_to_scope(url, scope_prefix)

        if result.error is not None:
            detail = f": {result.error_detail}" if result.error_detail else ""
            record.error = f"{result.error.value}{detail}"
            logger.warning("failed %s (%s)", rel, record.error)
            continue
        if "html" not in (result.content_type or "").lower():
            record.error = f"not_html: {result.content_type}"
            logger.warning("skipped %s (%s)", rel, record.error)
            continue

        final = normalize_url(result.final_url) or url
        if final != url:
            redirects.append((url, final))
            seen.add(final)

        soup = parse_html(result.content, result.charset)
        metrics, links = analyze_page(soup, final, scope_prefix)
        record.metrics = metrics
        new_links = 0
        for link in links:
            if link not in seen:
                seen.add(link)
                queue.append((link, depth + 1, url))
                new_links += 1
        logger.info(
            "ok %s chars=%d apis=%d code=%d nav=%s new_links=%d queued=%d",
            rel,
            metrics.content_chars,
            metrics.api_signature_count,
            metrics.code_block_count,
            metrics.is_navigation_page,
            new_links,
            len(queue),
        )

    return DiscoveryResult(
        scope_prefix=scope_prefix,
        seeds=normalized_seeds,
        pages=pages,
        redirects=redirects,
        pending_urls=[url for url, _, _ in queue],
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def main(argv: Sequence[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    """CLI entry point. ``transport`` replaces the network in tests."""
    parser = argparse.ArgumentParser(
        description="Discover TT-Metalium documentation pages (metadata only, no content)."
    )
    parser.add_argument(
        "--seed",
        action="append",
        dest="seeds",
        help="seed URL (repeatable). Default: the APIs index and the TT-Metalium root.",
    )
    parser.add_argument("--scope", default=DOCS_SCOPE, help="only URLs under this prefix")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    parser.add_argument(
        "--min-interval",
        type=float,
        default=1.0,
        help="seconds between requests (a larger robots.txt Crawl-delay wins)",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)

    scope: str = args.scope
    host = urlsplit(scope).hostname
    if not scope.startswith("https://") or not scope.endswith("/") or host is None:
        parser.error("--scope must be an https:// URL prefix ending with '/'")
    seeds: list[str] = args.seeds or list(DEFAULT_SEEDS)

    config = FetcherConfig(
        user_agent=DEFAULT_USER_AGENT,
        allowed_hosts=frozenset({host}),
        min_interval_s=args.min_interval,
    )
    started = time.monotonic()
    with PoliteFetcher(config, transport=transport) as fetcher:
        result = discover(fetcher, seeds, scope, args.max_pages)
        robots = {
            origin: {"status_code": policy.status_code, "policy": policy.mode}
            for origin, policy in fetcher.robots_policies.items()
        }
    elapsed = time.monotonic() - started

    payload = result.to_dict(
        generated_at=_utc_now(),
        run_info={
            "user_agent": DEFAULT_USER_AGENT,
            "min_interval_s": args.min_interval,
            "max_pages": args.max_pages,
            "elapsed_s": round(elapsed, 1),
            "robots": robots,
        },
    )
    out: Path = args.out
    atomic_write(out, json_bytes(payload))
    stats = payload["stats"]
    logger.info("wrote %s", out)
    logger.info(
        "pages=%d ok=%d failed=%d content=%d navigation=%d duplicates=%d truncated=%s (%.0fs)",
        stats["pages_fetched"],
        stats["ok"],
        stats["failed"],
        stats["content_pages"],
        stats["navigation_pages"],
        len(payload["duplicates"]),
        stats["truncated"],
        elapsed,
    )
    return 0 if stats["ok"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
