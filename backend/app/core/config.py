"""Configuration of the RAG pipeline (M7).

``config/rag.json`` holds the tunable, non-secret settings: retrieval depth, similarity
threshold, context budget, model and generation limits. Secrets never live in config
files. The OpenAI key comes from the server's environment (see ``Settings``, M8).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any

DEFAULT_RAG_CONFIG = Path("config/rag.json")
MAX_TOP_K = 100  # the repository's limit

_INT_FIELDS = frozenset(
    {"top_k", "max_top_k", "max_context_chars", "max_question_chars", "max_output_tokens",
     "max_retries", "rrf_k", "candidate_k", "rerank_candidates", "rerank_fusion_k"}
)  # fmt: skip
RETRIEVAL_MODES = ("dense", "bm25", "hybrid")
_FLOAT_FIELDS = frozenset({"min_similarity", "timeout_seconds"})
_OPTIONAL_FLOAT_FIELDS = frozenset({"temperature"})


class ConfigError(ValueError):
    """A configuration file is missing, unreadable or invalid."""


@dataclass(frozen=True)
class RagConfig:
    top_k: int  # chunks retrieved per question by default
    max_top_k: int  # the most a caller may ask for
    min_similarity: float  # chunks below this cosine similarity are not used
    max_context_chars: int  # documentation text sent to the LLM per question
    max_question_chars: int
    model: str
    max_output_tokens: int
    temperature: float | None  # None: the model's default
    timeout_seconds: float
    max_retries: int
    # Phase 2. dense: ChromaDB only (Phase 1). bm25: keyword search only. hybrid: both, merged
    # with reciprocal rank fusion. The similarity gate (min_similarity) applies in every mode.
    retrieval_mode: str = "dense"
    rrf_k: int = 60  # RRF constant: score = sum of 1 / (rrf_k + rank) over the two rankings
    candidate_k: int = 50  # chunks each retriever contributes to the fusion
    # Reranking: a cross-encoder (config/reranker.json) re-scores this many first-stage chunks
    # and keeps the best top_k. 0 = off.
    rerank_candidates: int = 0
    # 0: keep the reranker's order. > 0: blend it with the first-stage order by reciprocal rank
    # fusion with this constant, so one model's mistake cannot move a chunk on its own.
    rerank_fusion_k: int = 0
    # Which chunks the reranker sees in hybrid mode. fused: the top rerank_candidates of the
    # fused list. union: the top rerank_candidates / 2 of each search, so a chunk that only one
    # search ranks highly is still scored.
    rerank_pool: str = "fused"

    def __post_init__(self) -> None:
        checks = [
            (1 <= self.top_k <= self.max_top_k <= MAX_TOP_K,
             f"need 1 <= top_k <= max_top_k <= {MAX_TOP_K}"),
            (-1.0 <= self.min_similarity <= 1.0, "min_similarity must be between -1 and 1"),
            (self.max_context_chars >= 500, "max_context_chars must be at least 500"),
            (1 <= self.max_question_chars <= 10_000,
             "max_question_chars must be between 1 and 10000"),
            (bool(self.model.strip()), "model must not be empty"),
            (16 <= self.max_output_tokens <= 32_000,
             "max_output_tokens must be between 16 and 32000"),
            (self.temperature is None or 0.0 <= self.temperature <= 2.0,
             "temperature must be null or between 0 and 2"),
            (1 <= self.timeout_seconds <= 300, "timeout_seconds must be between 1 and 300"),
            (0 <= self.max_retries <= 5, "max_retries must be between 0 and 5"),
            (self.retrieval_mode in RETRIEVAL_MODES,
             f"retrieval_mode must be one of {', '.join(RETRIEVAL_MODES)}"),
            (1 <= self.rrf_k <= 1000, "rrf_k must be between 1 and 1000"),
            (self.max_top_k <= self.candidate_k <= MAX_TOP_K,
             f"need max_top_k <= candidate_k <= {MAX_TOP_K}"),
            (self.rerank_candidates == 0 or self.max_top_k <= self.rerank_candidates <= MAX_TOP_K,
             f"rerank_candidates must be 0 (off) or from max_top_k to {MAX_TOP_K}"),
            (0 <= self.rerank_fusion_k <= 1000, "rerank_fusion_k must be between 0 and 1000"),
            (self.rerank_pool in ("fused", "union"), "rerank_pool must be fused or union"),
        ]  # fmt: skip
        for ok, message in checks:
            if not ok:
                raise ConfigError(message)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RagConfig:
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - names - {"notes"})
        if unknown:
            raise ConfigError(f"unknown keys: {', '.join(unknown)}")
        optional = {f.name for f in fields(cls) if f.default is not MISSING}
        missing = sorted(names - set(data) - optional)
        if missing:
            raise ConfigError(f"missing keys: {', '.join(missing)}")
        values: dict[str, Any] = {}
        for name in names & set(data):
            value = data[name]
            is_number = isinstance(value, int | float) and not isinstance(value, bool)
            if name in _INT_FIELDS:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ConfigError(f"{name} must be an integer")
            elif name in _FLOAT_FIELDS:
                if not is_number:
                    raise ConfigError(f"{name} must be a number")
                value = float(value)
            elif name in _OPTIONAL_FLOAT_FIELDS:
                if value is not None and not is_number:
                    raise ConfigError(f"{name} must be a number or null")
                value = None if value is None else float(value)
            elif not isinstance(value, str):
                raise ConfigError(f"{name} must be a string")
            values[name] = value
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a JSON object")
    return data


def load_rag_config(path: Path = DEFAULT_RAG_CONFIG) -> RagConfig:
    return RagConfig.from_dict(read_json_object(path))


# -- server settings (from the environment) -----------------------------------------------------


def _settings_class() -> type:
    """Built lazily so that importing this module stays light for ingestion."""
    from pydantic import SecretStr  # noqa: PLC0415
    from pydantic_settings import BaseSettings, SettingsConfigDict  # noqa: PLC0415

    class Settings(BaseSettings):
        """Server settings: environment variables, or ``.env`` in the working directory.

        Only the backend reads these. ``openai_api_key`` is a SecretStr: printing or
        logging the settings shows ``**********`` instead of the key.
        """

        model_config = SettingsConfigDict(
            env_file=".env", env_file_encoding="utf-8", extra="ignore"
        )

        openai_api_key: SecretStr | None = None
        rag_config: Path = DEFAULT_RAG_CONFIG
        embedding_config: Path = Path("config/embedding.json")
        vector_store_config: Path = Path("config/vector_store.json")
        pricing_config: Path = Path("config/openai_pricing.json")
        reranker_config: Path = Path("config/reranker.json")

    return Settings


def load_settings() -> Any:
    """The server settings (a pydantic-settings object; see ``_settings_class``)."""
    return _settings_class()()
