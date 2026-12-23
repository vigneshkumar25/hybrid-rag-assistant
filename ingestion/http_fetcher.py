"""Polite HTTP fetching for documentation discovery (M1) and crawling (M2).

Responsibilities, and nothing else:

- identify with a generic User-Agent that carries no personal data;
- obey robots.txt with RFC 9309 semantics;
- space requests out (a minimum interval, or the robots Crawl-delay if larger);
- apply timeouts, and retry transient failures only, with exponential backoff;
- refuse requests to hosts outside an allow-list, including redirect hops;
- cap the response size.

HTML parsing is deliberately not done here.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import TracebackType
from typing import Protocol, Self
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "tt-metalium-docs-rag/0.1 (documentation indexing bot)"

# Transient conditions worth retrying. Every other 4xx is permanent: retrying cannot help.
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

# Response headers kept on the result (change detection in M2, backoff hints).
KEPT_HEADERS = ("content-type", "content-length", "etag", "last-modified", "retry-after")


class FetchErrorKind(StrEnum):
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    HTTP_STATUS = "http_status"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    DISALLOWED_BY_ROBOTS = "disallowed_by_robots"
    OFF_HOST = "off_host"
    TOO_LARGE = "too_large"


@dataclass(frozen=True)
class FetcherConfig:
    user_agent: str
    allowed_hosts: frozenset[str]
    min_interval_s: float = 1.0
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 30.0
    max_retries: int = 3
    backoff_base_s: float = 1.0
    backoff_max_s: float = 30.0
    max_bytes: int = 5_000_000
    max_redirects: int = 5
    respect_robots: bool = True

    def __post_init__(self) -> None:
        if not self.user_agent.strip():
            raise ValueError("user_agent must not be empty")
        if not self.allowed_hosts:
            raise ValueError("allowed_hosts must not be empty")
        if self.min_interval_s < 0 or self.backoff_base_s < 0 or self.backoff_max_s < 0:
            raise ValueError("intervals and backoff values must be >= 0")
        if self.connect_timeout_s <= 0 or self.read_timeout_s <= 0:
            raise ValueError("timeouts must be > 0")
        if self.max_retries < 0 or self.max_redirects < 0:
            raise ValueError("max_retries and max_redirects must be >= 0")
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")


@dataclass(frozen=True)
class FetchResult:
    url: str
    final_url: str
    status_code: int | None
    content: bytes = b""
    headers: Mapping[str, str] = field(default_factory=dict)
    attempts: int = 0
    elapsed_s: float = 0.0
    error: FetchErrorKind | None = None
    error_detail: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.status_code == 200

    @property
    def content_type(self) -> str | None:
        return self.headers.get("content-type")

    @property
    def charset(self) -> str | None:
        match = re.search(r"charset=([\w.-]+)", self.content_type or "", re.IGNORECASE)
        return match.group(1) if match else None


class Fetcher(Protocol):
    """What discovery and the crawler need from a fetcher (allows test doubles)."""

    def fetch(self, url: str, headers: Mapping[str, str] | None = None) -> FetchResult: ...


@dataclass(frozen=True)
class RobotsPolicy:
    """robots.txt outcome for one origin.

    ``mode`` is ``parsed`` (rules apply), ``allow_all`` (robots.txt unavailable, 4xx)
    or ``disallow_all`` (robots.txt unreachable: 5xx, 429, network failure).
    """

    origin: str
    status_code: int | None
    mode: str
    parser: RobotFileParser | None = None

    def can_fetch(self, user_agent: str, url: str) -> bool:
        if self.mode == "allow_all":
            return True
        if self.mode == "disallow_all":
            return False
        return self.parser is not None and self.parser.can_fetch(user_agent, url)

    def crawl_delay(self, user_agent: str) -> float | None:
        if self.parser is None:
            return None
        delay = self.parser.crawl_delay(user_agent)
        return float(delay) if delay is not None else None


class OffHostRequestError(Exception):
    """A request, or a redirect hop, targeted a host outside the allow-list."""


class _ResponseTooLarge(Exception):
    pass


@dataclass(frozen=True)
class _Attempt:
    status_code: int | None
    final_url: str
    content: bytes
    headers: Mapping[str, str]
    error: FetchErrorKind | None
    detail: str | None
    retryable: bool
    retry_after_s: float | None = None


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _parse_retry_after(value: str | None) -> float | None:
    """Retry-After in delta-seconds form. The HTTP-date form is ignored (normal backoff)."""
    if value is not None and value.strip().isdigit():
        return float(value.strip())
    return None


class PoliteFetcher:
    """Synchronous, single-host-friendly polite fetcher. Use as a context manager."""

    def __init__(
        self,
        config: FetcherConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self._config = config
        self._sleep = sleep
        self._clock = clock
        self._rng = rng or random.Random()  # noqa: S311 - retry jitter, not security
        self._robots: dict[str, RobotsPolicy] = {}
        self._last_request_at: float | None = None
        self._client = httpx.Client(
            headers={"User-Agent": config.user_agent},
            timeout=httpx.Timeout(config.read_timeout_s, connect=config.connect_timeout_s),
            follow_redirects=True,
            max_redirects=config.max_redirects,
            transport=transport,
            # Runs before every request, including each redirect hop.
            event_hooks={"request": [self._check_host]},
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    @property
    def robots_policies(self) -> dict[str, RobotsPolicy]:
        return dict(self._robots)

    def fetch(self, url: str, headers: Mapping[str, str] | None = None) -> FetchResult:
        started = self._clock()
        host = urlsplit(url).hostname
        if host not in self._config.allowed_hosts:
            return FetchResult(
                url=url,
                final_url=url,
                status_code=None,
                error=FetchErrorKind.OFF_HOST,
                error_detail=f"host {host!r} is not in the allow-list",
            )
        if self._config.respect_robots:
            policy = self._robots_policy(url)
            if not policy.can_fetch(self._config.user_agent, url):
                return FetchResult(
                    url=url,
                    final_url=url,
                    status_code=None,
                    error=FetchErrorKind.DISALLOWED_BY_ROBOTS,
                    error_detail=f"robots.txt policy: {policy.mode}",
                )
        return self._get_with_retries(url, headers, started)

    # -- robots.txt -------------------------------------------------------------

    def _robots_policy(self, url: str) -> RobotsPolicy:
        origin = _origin(url)
        cached = self._robots.get(origin)
        if cached is not None:
            return cached
        result = self._get_with_retries(f"{origin}/robots.txt", None, self._clock())
        policy = self._policy_from_result(origin, result)
        logger.info(
            "robots.txt for %s: status=%s policy=%s", origin, policy.status_code, policy.mode
        )
        self._robots[origin] = policy
        return policy

    @staticmethod
    def _policy_from_result(origin: str, result: FetchResult) -> RobotsPolicy:
        status = result.status_code
        # RFC 9309 section 2.3.1: 2xx -> parse the rules; 4xx ("unavailable") ->
        # no restrictions; 5xx or network failure ("unreachable") -> assume complete
        # disallow. 429 is treated as unreachable, to be conservative.
        if result.error is None and status is not None and 200 <= status < 300:
            parser = RobotFileParser()
            parser.parse(result.content.decode("utf-8", errors="replace").splitlines())
            return RobotsPolicy(origin, status, "parsed", parser)
        if status is not None and 400 <= status < 500 and status != 429:
            return RobotsPolicy(origin, status, "allow_all")
        return RobotsPolicy(origin, status, "disallow_all")

    # -- request mechanics --------------------------------------------------------

    def _check_host(self, request: httpx.Request) -> None:
        if request.url.host not in self._config.allowed_hosts:
            raise OffHostRequestError(f"blocked request to non-allowed host {request.url.host!r}")

    def _wait_for_slot(self, url: str) -> None:
        interval = self._config.min_interval_s
        policy = self._robots.get(_origin(url))
        if policy is not None:
            delay = policy.crawl_delay(self._config.user_agent)
            if delay is not None:
                interval = max(interval, delay)
        if self._last_request_at is not None:
            remaining = interval - (self._clock() - self._last_request_at)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = self._clock()

    def _get_with_retries(
        self, url: str, headers: Mapping[str, str] | None, started: float
    ) -> FetchResult:
        attempts = 0
        while True:
            attempts += 1
            self._wait_for_slot(url)
            attempt = self._attempt(url, headers)
            if not attempt.retryable or attempts > self._config.max_retries:
                return FetchResult(
                    url=url,
                    final_url=attempt.final_url,
                    status_code=attempt.status_code,
                    content=attempt.content if attempt.error is None else b"",
                    headers=attempt.headers,
                    attempts=attempts,
                    elapsed_s=self._clock() - started,
                    error=attempt.error,
                    error_detail=attempt.detail,
                )
            delay = self._backoff_delay(attempts, attempt.retry_after_s)
            logger.warning(
                "transient failure for %s (%s); retry %d/%d in %.1fs",
                url,
                attempt.detail,
                attempts,
                self._config.max_retries,
                delay,
            )
            self._sleep(delay)

    def _attempt(self, url: str, headers: Mapping[str, str] | None) -> _Attempt:
        try:
            status, final_url, content, kept = self._get_once(url, headers)
        except OffHostRequestError as exc:
            return _Attempt(None, url, b"", {}, FetchErrorKind.OFF_HOST, str(exc), False)
        except _ResponseTooLarge as exc:
            return _Attempt(None, url, b"", {}, FetchErrorKind.TOO_LARGE, str(exc), False)
        except httpx.TooManyRedirects:
            return _Attempt(
                None, url, b"", {}, FetchErrorKind.TOO_MANY_REDIRECTS, "TooManyRedirects", False
            )
        except httpx.TimeoutException as exc:
            return _Attempt(None, url, b"", {}, FetchErrorKind.TIMEOUT, type(exc).__name__, True)
        except httpx.TransportError as exc:
            return _Attempt(None, url, b"", {}, FetchErrorKind.CONNECTION, type(exc).__name__, True)
        except httpx.RequestError as exc:  # e.g. content decoding errors: not transient
            return _Attempt(
                None, url, b"", {}, FetchErrorKind.CONNECTION, type(exc).__name__, False
            )
        if status in RETRYABLE_STATUS_CODES:
            return _Attempt(
                status,
                final_url,
                content,
                kept,
                FetchErrorKind.HTTP_STATUS,
                f"HTTP {status}",
                True,
                _parse_retry_after(kept.get("retry-after")),
            )
        if status >= 400:
            return _Attempt(
                status,
                final_url,
                content,
                kept,
                FetchErrorKind.HTTP_STATUS,
                f"HTTP {status}",
                False,
            )
        return _Attempt(status, final_url, content, kept, None, None, False)

    def _get_once(
        self, url: str, headers: Mapping[str, str] | None
    ) -> tuple[int, str, bytes, dict[str, str]]:
        limit = self._config.max_bytes
        with self._client.stream("GET", url, headers=dict(headers or {})) as response:
            declared = response.headers.get("content-length")
            if declared is not None and declared.isdigit() and int(declared) > limit:
                raise _ResponseTooLarge(f"declared size {declared} bytes exceeds {limit}")
            received = bytearray()
            for chunk in response.iter_bytes():
                received.extend(chunk)
                if len(received) > limit:
                    raise _ResponseTooLarge(f"response exceeds {limit} bytes")
            kept = {
                name: response.headers[name] for name in KEPT_HEADERS if name in response.headers
            }
            return response.status_code, str(response.url), bytes(received), kept

    def _backoff_delay(self, attempt: int, retry_after_s: float | None) -> float:
        if retry_after_s is not None:
            return min(retry_after_s, self._config.backoff_max_s)
        base = self._config.backoff_base_s * (2.0 ** (attempt - 1))
        jitter = self._rng.uniform(0, base * 0.1)
        return min(base + jitter, self._config.backoff_max_s)
