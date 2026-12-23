"""Cross-encoder reranking (B, after Phase 2).

The first-stage search (dense, BM25 or hybrid) proposes ``rerank_candidates`` chunks; a
cross-encoder reads the question and each chunk together and scores how well the chunk
answers it; the best ``top_k`` by that score go on to the similarity gate and the LLM.

Same safety rules as the embedding model: a pinned commit, safetensors weights only, no
remote code, runs locally on the CPU. Nothing is sent to another service.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from backend.app.core.config import ConfigError, read_json_object

DEFAULT_RERANKER_CONFIG = Path("config/reranker.json")
_REVISION = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class RerankerConfig:
    model_name: str
    model_revision: str  # a 40-character commit hash, never a branch
    max_length: int  # tokens per (question, chunk) pair; longer pairs are truncated
    batch_size: int
    device: str

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ConfigError("reranker model_name must not be empty")
        if not _REVISION.fullmatch(self.model_revision):
            raise ConfigError("reranker model_revision must be a 40-character commit hash")
        if not 64 <= self.max_length <= 8192:
            raise ConfigError("reranker max_length must be between 64 and 8192")
        if not 1 <= self.batch_size <= 256:
            raise ConfigError("reranker batch_size must be between 1 and 256")


def load_config(path: Path = DEFAULT_RERANKER_CONFIG) -> RerankerConfig:
    data = read_json_object(path)
    data.pop("notes", None)
    try:
        return RerankerConfig(**data)
    except TypeError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


class Reranker(Protocol):
    def score(self, question: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Higher score = more relevant. Scores are only comparable within one question."""

    def __init__(self, model: Any, config: RerankerConfig) -> None:
        self._model = model
        self.config = config

    @classmethod
    def load(cls, config: RerankerConfig) -> CrossEncoderReranker:
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        from sentence_transformers import CrossEncoder  # heavy: imports torch

        model = CrossEncoder(
            config.model_name,
            revision=config.model_revision,
            device=config.device,
            max_length=config.max_length,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        return cls(model, config)

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict(
            [(question, text) for text in texts],
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


def rerank_order(
    reranker: Reranker, question: str, texts: Sequence[str]
) -> tuple[list[int], float]:
    """Positions of ``texts`` from best to worst (ties keep the first-stage order), and ms."""
    started = time.perf_counter()
    scores = reranker.score(question, texts)
    order = sorted(range(len(texts)), key=lambda i: -scores[i])
    return order, (time.perf_counter() - started) * 1000
