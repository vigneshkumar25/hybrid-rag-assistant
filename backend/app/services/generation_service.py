"""Answer generation with the official OpenAI SDK (M7).

* The API key is passed in by the composition root, which reads it from the server's
  environment (M8). It is never logged, returned or put in an error message. OpenAI's own
  error texts can echo part of a key, so they are replaced by fixed messages here.
* Timeouts and retries are the SDK's own: exponential backoff on connection errors, 408,
  409, 429 and 5xx responses, up to ``max_retries``.
* ``store=False``: OpenAI is asked not to keep the response for later retrieval.
* Failures raise ``GenerationError`` with a kind the API layer maps to a status code. A
  failed generation never yields a made-up answer.
* Token usage is returned with every answer; cost is estimated from
  ``config/openai_pricing.json`` (``PricingTable``) when the model is listed there.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from backend.app.core.config import ConfigError, RagConfig, read_json_object

logger = logging.getLogger(__name__)

DEFAULT_PRICING = Path("config/openai_pricing.json")


class GenerationError(RuntimeError):
    """The answer could not be generated. ``kind`` says why; the message holds no secrets."""

    def __init__(self, kind: str, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.kind = kind  # rate_limited, timeout, unavailable, auth, bad_request, refused, ...
        self.retryable = retryable


@dataclass(frozen=True)
class Generation:
    text: str
    model: str  # as reported by OpenAI (may carry a date suffix)
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int  # includes reasoning tokens
    reasoning_tokens: int
    truncated: bool  # stopped at max_output_tokens
    latency_ms: float


class Generator(Protocol):
    def generate(self, instructions: str, input_text: str) -> Generation: ...


# -- pricing -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPrice:
    input: float  # USD per 1M tokens
    cached_input: float
    output: float


@dataclass(frozen=True)
class PricingTable:
    as_of: str
    source: str
    currency: str
    prices: Mapping[str, ModelPrice]

    def cost(
        self, model: str, input_tokens: int, cached_input_tokens: int, output_tokens: int
    ) -> float | None:
        """Estimated cost in ``currency``, or None if the model is not in the table."""
        price = self.prices.get(model)
        if price is None:
            return None
        uncached = max(input_tokens - cached_input_tokens, 0)
        total = (
            uncached * price.input
            + cached_input_tokens * price.cached_input
            + output_tokens * price.output
        )
        return total / 1_000_000


def load_pricing(path: Path = DEFAULT_PRICING) -> PricingTable:
    data = read_json_object(path)
    try:
        prices = {
            str(model): ModelPrice(
                input=float(entry["input"]),
                cached_input=float(entry["cached_input"]),
                output=float(entry["output"]),
            )
            for model, entry in dict(data["per_million_tokens"]).items()
        }
        table = PricingTable(
            as_of=str(data["as_of"]),
            source=str(data["source"]),
            currency=str(data["currency"]),
            prices=prices,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: invalid pricing table ({type(exc).__name__}: {exc})") from exc
    for model, price in table.prices.items():
        if not all(
            math.isfinite(v) and v >= 0 for v in (price.input, price.cached_input, price.output)
        ):
            raise ConfigError(f"{path}: prices for {model} must be non-negative numbers")
    return table


# -- OpenAI ------------------------------------------------------------------------------------


def _usage_number(usage: Any, *path: str) -> int:
    value: Any = usage
    for name in path:
        value = getattr(value, name, None)
        if value is None:
            return 0
    return int(value) if isinstance(value, int) else 0


class OpenAIGenerator:
    def __init__(self, config: RagConfig, api_key: str, *, client: Any = None) -> None:
        if not api_key or not api_key.strip():
            raise ConfigError("OPENAI_API_KEY is not set")
        self._config = config
        if client is None:
            from openai import OpenAI  # noqa: PLC0415 - only the backend needs the SDK

            client = OpenAI(
                api_key=api_key,
                timeout=config.timeout_seconds,
                max_retries=config.max_retries,
            )
        self._client = client

    def generate(self, instructions: str, input_text: str) -> Generation:
        import openai  # noqa: PLC0415

        request: dict[str, Any] = {
            "model": self._config.model,
            "instructions": instructions,
            "input": input_text,
            "max_output_tokens": self._config.max_output_tokens,
            "store": False,
        }
        if self._config.temperature is not None:
            request["temperature"] = self._config.temperature
        started = time.perf_counter()
        try:
            response = self._client.responses.create(**request)
        # Order matters: the SDK's timeout error is a kind of connection error.
        except openai.APITimeoutError as exc:
            raise GenerationError(
                "timeout", "OpenAI did not answer in time", retryable=True
            ) from exc
        except openai.APIConnectionError as exc:
            raise GenerationError("unavailable", "could not reach OpenAI", retryable=True) from exc
        except openai.RateLimitError as exc:
            raise GenerationError(
                "rate_limited", "OpenAI rate limit or quota reached", retryable=True
            ) from exc
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise GenerationError(
                "auth", "OpenAI rejected the server's API key or its permissions", retryable=False
            ) from exc
        except openai.APIStatusError as exc:
            status = exc.status_code
            if status >= 500:
                raise GenerationError(
                    "unavailable", f"OpenAI server error (HTTP {status})", retryable=True
                ) from exc
            raise GenerationError(
                "bad_request",
                f"OpenAI rejected the request (HTTP {status}); check the model name and settings",
                retryable=False,
            ) from exc
        except openai.OpenAIError as exc:
            raise GenerationError(
                "api_error", f"OpenAI client error ({type(exc).__name__})", retryable=False
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        return self._read(response, latency_ms)

    def _read(self, response: Any, latency_ms: float) -> Generation:
        status = getattr(response, "status", None)
        reason = getattr(getattr(response, "incomplete_details", None), "reason", None)
        if status == "failed":
            raise GenerationError("api_error", "OpenAI reported a failed response", retryable=True)
        if status == "incomplete" and reason == "content_filter":
            raise GenerationError(
                "refused", "OpenAI's content filter stopped the answer", retryable=False
            )
        text = (getattr(response, "output_text", "") or "").strip()
        if not text:
            detail = f" ({reason})" if reason else ""
            raise GenerationError(
                "empty", f"OpenAI returned no answer text{detail}", retryable=False
            )
        usage = getattr(response, "usage", None)
        return Generation(
            text=text,
            model=str(getattr(response, "model", "") or self._config.model),
            input_tokens=_usage_number(usage, "input_tokens"),
            cached_input_tokens=_usage_number(usage, "input_tokens_details", "cached_tokens"),
            output_tokens=_usage_number(usage, "output_tokens"),
            reasoning_tokens=_usage_number(usage, "output_tokens_details", "reasoning_tokens"),
            truncated=status == "incomplete" and reason == "max_output_tokens",
            latency_ms=latency_ms,
        )
