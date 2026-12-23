"""Crawler: conditional requests, change detection, failures, storage safety, state.

Runs against a synthetic site served by httpx.MockTransport (no network). Synthetic
HTML is used instead of real pages so third-party content is not redistributed.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import httpx
import pytest

from ingestion.crawler import (
    CrawlResult,
    Outcome,
    crawl,
    load_state,
    raw_relative_path,
    update_manifest,
)
from ingestion.crawler import main as crawler_main
from ingestion.html_utils import main_content_hash, parse_html
from ingestion.http_fetcher import FetcherConfig, PoliteFetcher

HOST = "docs.example.com"
SCOPE = f"https://{HOST}/tt-metal/latest/tt-metalium/"
SCOPE_PATH = "/tt-metal/latest/tt-metalium/"
LAST_MODIFIED = "Tue, 08 Dec 2026 00:38:59 GMT"
GLYPH = ""

MAIN_ONE = f'<section><h1>cb_wait_front<a class="headerlink" href="#x">{GLYPH}</a></h1><p>Waits for tiles.</p></section>'
MAIN_TWO = "<section><h1>noc_async_read</h1><p>Reads   over the\n NoC.</p></section>"


def page_html(main: str | None, footer: str = "Built on 2026-12-08") -> bytes:
    main_html = f'<div class="document" role="main">{main}</div>' if main is not None else ""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"/>
<title>Page — TT-Metalium documentation</title></head><body>
<div class="wy-menu wy-menu-vertical"><ul><li><a href="other.html">nav</a></li></ul></div>
{main_html}<footer>{footer}</footer></body></html>""".encode()


def html_response(body: bytes, etag: str) -> httpx.Response:
    return httpx.Response(
        200,
        content=body,
        headers={
            "content-type": "text/html; charset=utf-8",
            "etag": etag,
            "last-modified": LAST_MODIFIED,
        },
    )


@dataclass
class FakeSite:
    """Serves published pages; honours If-None-Match like the real host (GitHub Pages)."""

    pages: dict[str, tuple[bytes, str]] = field(default_factory=dict)
    overrides: dict[str, Callable[[httpx.Request], httpx.Response]] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)

    def publish(self, rel: str, body: bytes) -> str:
        etag = f'W/"{hashlib.sha256(body).hexdigest()[:12]}"'
        self.pages[SCOPE_PATH + rel] = (body, etag)
        return etag

    def unpublish(self, rel: str) -> None:
        del self.pages[SCOPE_PATH + rel]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path in self.overrides:
            return self.overrides[path](request)
        if path not in self.pages:
            return httpx.Response(404)
        body, etag = self.pages[path]
        if request.headers.get("if-none-match") == etag:
            return httpx.Response(304, headers={"etag": etag})
        return html_response(body, etag)


@dataclass
class Env:
    site: FakeSite
    raw_dir: Path
    state_path: Path
    clock: itertools.count[int] = field(default_factory=lambda: itertools.count(1))

    def now(self) -> str:
        return f"2026-12-08T10:00:{next(self.clock):02d}Z"

    def crawl(self, manifest: dict[str, Any], *, force: bool = False) -> CrawlResult:
        config = FetcherConfig(
            user_agent="test-agent/1.0",
            allowed_hosts=frozenset({HOST}),
            min_interval_s=0.0,
            respect_robots=False,  # robots handling is covered by the fetcher tests
            max_retries=0,
        )
        transport = httpx.MockTransport(self.site.handler)
        with PoliteFetcher(config, transport=transport, sleep=lambda _s: None) as fetcher:
            return crawl(
                fetcher, manifest, self.raw_dir, self.state_path, force=force, now=self.now
            )


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(FakeSite(), tmp_path / "raw" / "html", tmp_path / "raw" / "crawl_state.json")


def make_manifest(*rels: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "scope_prefix": SCOPE,
        "pages": [
            {
                "url": SCOPE + rel,
                "title": rel,
                "category": "compute_apis",
                "reason": "test",
                "crawl_status": "discovered",
                "content_hash": "sha256:from-discovery",
            }
            for rel in rels
        ],
        "coverage_notes": ["unchanged by the crawler"],
    }


def expected_hash(body: bytes) -> str | None:
    return main_content_hash(parse_html(body))


# -- first crawl --------------------------------------------------------------------


def test_first_crawl_stores_exact_bytes_and_state(env: Env) -> None:
    body = page_html(MAIN_ONE)
    etag = env.site.publish("apis/one.html", body)
    env.site.publish("two.html", page_html(MAIN_TWO))

    result = env.crawl(make_manifest("apis/one.html", "two.html"))

    assert [p.outcome for p in result.pages] == [Outcome.NEW, Outcome.NEW]
    assert (env.raw_dir / "apis" / "one.html").read_bytes() == body
    state = load_state(env.state_path)[SCOPE + "apis/one.html"]
    assert state.raw_file == "apis/one.html"
    assert state.content_hash == expected_hash(body)
    assert state.raw_sha256 == "sha256:" + hashlib.sha256(body).hexdigest()
    assert (state.etag, state.last_modified) == (etag, LAST_MODIFIED)
    assert (state.crawl_status, state.consecutive_failures, state.last_error) == (
        "crawled",
        0,
        None,
    )
    assert not any("if-none-match" in r.headers for r in env.site.requests)
    saved = json.loads(env.state_path.read_text(encoding="utf-8"))
    assert saved["last_run"]["status"] == "complete"
    assert saved["last_run"]["counts"]["new"] == 2


# -- re-crawls ------------------------------------------------------------------------


def test_unchanged_page_is_revalidated_with_304_and_not_downloaded(env: Env) -> None:
    etag = env.site.publish("one.html", page_html(MAIN_ONE))
    manifest = make_manifest("one.html")
    env.crawl(manifest)
    stored = env.raw_dir / "one.html"
    written_at = stored.stat().st_mtime_ns
    env.site.requests.clear()

    result = env.crawl(manifest)

    page = result.pages[0]
    assert (page.outcome, page.status_code, page.conditional) == (Outcome.UNCHANGED, 304, True)
    assert page.downloaded_bytes == 0
    request = env.site.requests[0]
    assert request.headers["if-none-match"] == etag
    assert request.headers["if-modified-since"] == LAST_MODIFIED
    assert stored.stat().st_mtime_ns == written_at
    assert result.states[SCOPE + "one.html"].crawl_status == "unchanged"


def test_rebuilt_page_with_same_main_content_is_unchanged_but_copy_is_refreshed(
    env: Env,
) -> None:
    manifest = make_manifest("one.html")
    env.site.publish("one.html", page_html(MAIN_ONE, footer="Built on 2026-12-08"))
    env.crawl(manifest)
    rebuilt = page_html(MAIN_ONE, footer="Built on 2026-12-09")  # new bytes, new ETag
    new_etag = env.site.publish("one.html", rebuilt)

    result = env.crawl(manifest)

    page = result.pages[0]
    assert (page.outcome, page.status_code, page.conditional) == (Outcome.UNCHANGED, 200, True)
    assert (env.raw_dir / "one.html").read_bytes() == rebuilt
    state = result.states[SCOPE + "one.html"]
    assert state.etag == new_etag
    assert state.last_changed_at is not None and state.last_checked_at is not None
    assert state.last_changed_at < state.last_checked_at  # set by the first crawl only


def test_changed_main_content_is_detected(env: Env) -> None:
    manifest = make_manifest("one.html")
    env.site.publish("one.html", page_html(MAIN_ONE))
    first = env.crawl(manifest).states[SCOPE + "one.html"]
    changed = page_html(MAIN_ONE.replace("Waits for tiles.", "Blocks until tiles arrive."))
    env.site.publish("one.html", changed)

    result = env.crawl(manifest)

    state = result.states[SCOPE + "one.html"]
    assert result.pages[0].outcome is Outcome.CHANGED
    assert state.content_hash == expected_hash(changed) != first.content_hash
    assert state.crawl_status == "crawled"
    assert state.last_changed_at == state.last_checked_at
    assert (env.raw_dir / "one.html").read_bytes() == changed


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_missing_or_corrupted_copy_triggers_a_full_download(env: Env, damage: str) -> None:
    body = page_html(MAIN_ONE)
    env.site.publish("one.html", body)
    manifest = make_manifest("one.html")
    env.crawl(manifest)
    stored = env.raw_dir / "one.html"
    if damage == "delete":
        stored.unlink()
    else:
        stored.write_bytes(b"truncated")
    env.site.requests.clear()

    result = env.crawl(manifest)

    assert "if-none-match" not in env.site.requests[0].headers
    assert (result.pages[0].outcome, result.pages[0].status_code) == (Outcome.UNCHANGED, 200)
    assert stored.read_bytes() == body


def test_force_ignores_validators(env: Env) -> None:
    env.site.publish("one.html", page_html(MAIN_ONE))
    manifest = make_manifest("one.html")
    env.crawl(manifest)
    env.site.requests.clear()

    result = env.crawl(manifest, force=True)

    assert "if-none-match" not in env.site.requests[0].headers
    assert (result.pages[0].status_code, result.pages[0].conditional) == (200, False)


# -- failures -------------------------------------------------------------------------


def raise_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def raise_connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("down", request=request)


@pytest.mark.parametrize(
    ("respond", "expected_detail"),
    [
        (lambda _r: httpx.Response(404), "http_status: HTTP 404"),
        (lambda _r: httpx.Response(503), "http_status: HTTP 503"),
        (raise_timeout, "timeout: ReadTimeout"),
        (raise_connect_error, "connection: ConnectError"),
    ],
    ids=["404", "503", "timeout", "connection"],
)
def test_failure_keeps_the_last_good_copy(
    env: Env,
    respond: Callable[[httpx.Request], httpx.Response],
    expected_detail: str,
) -> None:
    body = page_html(MAIN_ONE)
    env.site.publish("one.html", body)
    manifest = make_manifest("one.html")
    good = env.crawl(manifest).states[SCOPE + "one.html"]
    env.site.overrides[SCOPE_PATH + "one.html"] = respond

    result = env.crawl(manifest)
    env.crawl(manifest)

    page = result.pages[0]
    assert page.outcome is Outcome.FAILED
    assert page.detail is not None and page.detail.startswith(expected_detail)
    assert result.failed == [page]
    state = load_state(env.state_path)[SCOPE + "one.html"]
    assert (state.crawl_status, state.consecutive_failures) == ("failed", 2)
    assert (state.raw_file, state.content_hash) == (good.raw_file, good.content_hash)
    assert (env.raw_dir / "one.html").read_bytes() == body


# -- state, removal, manifest -----------------------------------------------------------


def test_pages_removed_from_the_manifest_are_deleted(env: Env) -> None:
    env.site.publish("one.html", page_html(MAIN_ONE))
    env.site.publish("two.html", page_html(MAIN_TWO))
    env.crawl(make_manifest("one.html", "two.html"))

    result = env.crawl(make_manifest("one.html"))

    assert result.removed == [SCOPE + "two.html"]
    assert result.counts()["removed"] == 1
    assert not (env.raw_dir / "two.html").exists()
    assert (env.raw_dir / "one.html").exists()
    assert set(load_state(env.state_path)) == {SCOPE + "one.html"}


def test_state_is_saved_after_every_page(env: Env) -> None:
    env.site.publish("one.html", page_html(MAIN_ONE))

    def crash(_request: httpx.Request) -> httpx.Response:
        raise RuntimeError("simulated interruption")

    env.site.overrides[SCOPE_PATH + "two.html"] = crash
    with pytest.raises(RuntimeError):
        env.crawl(make_manifest("one.html", "two.html"))

    saved = json.loads(env.state_path.read_text(encoding="utf-8"))
    assert saved["last_run"]["status"] == "in_progress"
    assert [p["url"] for p in saved["pages"]] == [SCOPE + "one.html"]
    assert not list(env.state_path.parent.glob("*.tmp"))


def test_update_manifest_changes_only_crawl_fields(env: Env) -> None:
    body = page_html(MAIN_ONE)
    env.site.publish("one.html", body)
    manifest = make_manifest("one.html", "missing.html")
    before = json.dumps(manifest, sort_keys=True)
    result = env.crawl(manifest)

    updated = update_manifest(manifest, result.states)

    assert json.dumps(manifest, sort_keys=True) == before  # input not mutated
    one, missing = updated["pages"]
    assert (one["crawl_status"], one["content_hash"]) == ("crawled", expected_hash(body))
    assert (missing["crawl_status"], missing["content_hash"]) == ("failed", "sha256:from-discovery")
    assert result.pages[0].changed_since_manifest is True
    for key in ("title", "category", "reason", "url"):
        assert one[key] == manifest["pages"][0][key]
    assert updated["coverage_notes"] == manifest["coverage_notes"]


# -- validation ---------------------------------------------------------------------------


def test_raw_relative_path_mirrors_the_url() -> None:
    url = SCOPE + "tt_metal/apis/kernel_apis/cb_wait_front.html"
    assert raw_relative_path(url, SCOPE) == PurePosixPath(
        "tt_metal/apis/kernel_apis/cb_wait_front.html"
    )


# -- command line (pre-M6 audit: the entry point itself was untested) ----------------------


def run_cli(tmp_path: Path, site: FakeSite, manifest: dict[str, Any] | None = None) -> int:
    manifest_path = tmp_path / "page_manifest.json"
    if manifest is not None:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return crawler_main(
        [
            "--manifest",
            str(manifest_path),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--state",
            str(tmp_path / "crawl_state.json"),
            "--min-interval",
            "0",
            "--log-level",
            "WARNING",
        ],
        transport=httpx.MockTransport(site.handler),
    )


def manifest_statuses(tmp_path: Path) -> list[str]:
    data = json.loads((tmp_path / "page_manifest.json").read_text(encoding="utf-8"))
    return [page["crawl_status"] for page in data["pages"]]


def test_cli_crawls_revalidates_and_updates_the_manifest(tmp_path: Path) -> None:
    site = FakeSite()
    site.publish("one.html", page_html(MAIN_ONE))
    site.publish("two.html", page_html(MAIN_TWO))
    assert run_cli(tmp_path, site, make_manifest("one.html", "two.html")) == 0
    assert sorted(p.name for p in (tmp_path / "raw").rglob("*.html")) == ["one.html", "two.html"]
    assert manifest_statuses(tmp_path) == ["crawled", "crawled"]  # D-017 vocabulary

    site.requests.clear()
    assert run_cli(tmp_path, site) == 0  # the manifest written by the first run
    assert manifest_statuses(tmp_path) == ["unchanged", "unchanged"]
    pages = [r for r in site.requests if r.url.path.endswith(".html")]
    assert len(pages) == 2
    assert all(r.headers.get("if-none-match") for r in pages)
