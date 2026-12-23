"""Embedding service: turns text into vectors with a local Sentence Transformers model.

This module is the one place that decides how text becomes a vector (D-021):

* ingestion (``ingestion/embedder.py``) embeds chunk texts ("passages") in batches;
* the backend (M7/M8) embeds user questions ("queries") at request time.

A query vector can only be compared with passage vectors that came from the same model,
the same model revision and the same text formatting, so callers never format text
themselves.

Model (D-020): ``BAAI/bge-small-en-v1.5``, pinned to one commit of its Hugging Face
repository. It is loaded from safetensors only, because pickle-based weight files can
execute code when loaded, and never with ``trust_remote_code``. It runs locally and calls
no external API.

From text to vector:

* A query gets the model's retrieval instruction prepended. A passage gets
  ``passage_instruction``, which is empty for bge v1.5 as the model card prescribes.
* An input longer than the model window is rejected (``InputTooLongError``) rather than
  silently truncated, because a truncated passage would be found by its first part only.
* Vectors are L2-normalized here, whatever the model does, so the cosine similarity of
  two vectors is their dot product.
* Every result is checked for its shape, finite values and non-zero length.

Importing this module is cheap. ``sentence_transformers``, which imports torch (about
13 s on the development machine), is imported only when the real model is loaded.
Nothing here logs input text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("config/embedding.json")
MAX_BATCH_SIZE = 1024
MIN_SEQ_LENGTH = 16
MIN_NORM = 1e-6  # below this a vector has no usable direction
# Versions recorded with every set of vectors (ingestion report, M6 index metadata).
LIBRARIES = (
    "sentence-transformers",
    "transformers",
    "torch",
    "tokenizers",
    "huggingface-hub",
    "numpy",
)

_REVISION = re.compile(r"[0-9a-f]{40}")
_INT_FIELDS = frozenset({"dimension", "max_seq_length", "batch_size"})
# The fields that determine a passage vector. batch_size and device do not: the same text
# gives the same vector (measured: max difference 9e-8 between batch sizes 3 and 32).
# query_instruction only affects query vectors, which are computed at request time.
_PASSAGE_FIELDS = (
    "model_name",
    "model_revision",
    "dimension",
    "max_seq_length",
    "passage_instruction",
)

Vector = NDArray[np.float32]
Matrix = NDArray[np.float32]


class EmbeddingConfigError(ValueError):
    """The embedding configuration is invalid."""


class EmbeddingError(RuntimeError):
    """The model could not be used, or produced unusable output."""


class InputTooLongError(EmbeddingError):
    """One or more inputs exceed the model window. Carries positions and token counts, no text."""

    def __init__(self, kind: str, too_long: Sequence[tuple[int, int]], limit: int) -> None:
        self.kind = kind
        self.too_long = list(too_long)
        self.limit = limit
        shown = ", ".join(f"#{index}: {tokens} tokens" for index, tokens in self.too_long[:5])
        more = f" and {len(self.too_long) - 5} more" if len(self.too_long) > 5 else ""
        super().__init__(
            f"{len(self.too_long)} {kind} text(s) exceed the {limit}-token model window "
            f"({shown}{more})"
        )


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str
    model_revision: str  # a commit hash: the exact model files, never a moving branch
    dimension: int  # the vector size the model must produce; checked when it loads
    max_seq_length: int  # model window in tokens, [CLS]/[SEP] included
    query_instruction: str  # prepended to questions
    passage_instruction: str  # prepended to chunk texts
    batch_size: int
    device: str

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise EmbeddingConfigError("model_name must not be empty")
        if not _REVISION.fullmatch(self.model_revision):
            raise EmbeddingConfigError(
                "model_revision must be a 40-character commit hash, so the model files "
                "cannot change underneath the index"
            )
        if self.dimension < 1:
            raise EmbeddingConfigError("dimension must be positive")
        if self.max_seq_length < MIN_SEQ_LENGTH:
            raise EmbeddingConfigError(f"max_seq_length must be at least {MIN_SEQ_LENGTH}")
        if not 1 <= self.batch_size <= MAX_BATCH_SIZE:
            raise EmbeddingConfigError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
        if not self.device.strip():
            raise EmbeddingConfigError("device must not be empty (for example 'cpu')")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EmbeddingConfig:
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - names - {"notes"})
        if unknown:
            raise EmbeddingConfigError(f"unknown keys: {', '.join(unknown)}")
        missing = sorted(names - set(data))
        if missing:
            raise EmbeddingConfigError(f"missing keys: {', '.join(missing)}")
        for name in sorted(names):
            value = data[name]
            if name in _INT_FIELDS:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise EmbeddingConfigError(f"{name} must be an integer")
            elif not isinstance(value, str):
                raise EmbeddingConfigError(f"{name} must be a string")
        return cls(**{name: data[name] for name in names})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def passage_fingerprint(self) -> str:
        """Identifies how passage vectors are produced; cached vectors are valid only under it."""
        payload = {name: getattr(self, name) for name in _PASSAGE_FIELDS}
        payload["normalized"] = True
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    def model_info(self) -> dict[str, Any]:
        """What a stored set of vectors must record so it can be checked against queries."""
        return {
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "dimension": self.dimension,
            "max_seq_length": self.max_seq_length,
            "query_instruction": self.query_instruction,
            "passage_instruction": self.passage_instruction,
            "normalized": True,
            "similarity": "cosine (dot product of unit vectors)",
            "passage_fingerprint": self.passage_fingerprint(),
        }


def load_config(path: Path = DEFAULT_CONFIG) -> EmbeddingConfig:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EmbeddingConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise EmbeddingConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EmbeddingConfigError(f"{path} must contain a JSON object")
    return EmbeddingConfig.from_dict(data)


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


class TextEncoder(Protocol):
    """What the service needs from a model: the real one below, or a fake in tests."""

    @property
    def dimension(self) -> int: ...

    @property
    def max_seq_length(self) -> int: ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Tokens per text as the model sees it, special tokens included."""
        ...

    def encode(self, texts: Sequence[str], batch_size: int) -> NDArray[Any]:
        """One row per text, in order. Need not be normalized."""
        ...


class SentenceTransformerEncoder:
    """TextEncoder backed by a loaded SentenceTransformer."""

    def __init__(self, model: SentenceTransformer) -> None:
        self._model = model

    @property
    def dimension(self) -> int:
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise EmbeddingError("the model does not report its embedding dimension")
        return int(dimension)

    @property
    def max_seq_length(self) -> int:
        return _window(self._model)

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        encoded = self._model.tokenizer(
            list(texts), add_special_tokens=True, truncation=False, padding=False
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def encode(self, texts: Sequence[str], batch_size: int) -> NDArray[Any]:
        # Sentence Transformers sorts the texts by length and pads per batch, which is
        # faster than embedding them one by one. It returns rows in input order.
        output = self._model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,  # done by the service for every model
            show_progress_bar=False,
        )
        return np.asarray(output)


def _window(model: SentenceTransformer) -> int:
    window = model.max_seq_length
    if window is None:
        raise EmbeddingError("the model does not report its maximum sequence length")
    return int(window)


def load_sentence_transformer(config: EmbeddingConfig) -> SentenceTransformerEncoder:
    """Load the pinned model from the Hugging Face cache, downloading it on first use.

    Set HF_HUB_OFFLINE=1 to forbid network access once the model is cached, as the
    backend image will (M10).
    """
    # Opt out of Hugging Face usage telemetry unless the operator chose otherwise.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from sentence_transformers import SentenceTransformer  # heavy: imports torch

    model = SentenceTransformer(
        config.model_name,
        revision=config.model_revision,
        device=config.device,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    window = _window(model)
    if config.max_seq_length > window:
        raise EmbeddingError(
            f"max_seq_length {config.max_seq_length} exceeds the {window}-token window "
            f"of {config.model_name}"
        )
    model.max_seq_length = config.max_seq_length
    return SentenceTransformerEncoder(model)


class EmbeddingService:
    """Embeds passages and queries consistently; checks every result."""

    def __init__(self, config: EmbeddingConfig, encoder: TextEncoder) -> None:
        if encoder.dimension != config.dimension:
            raise EmbeddingError(
                f"{config.model_name} produces {encoder.dimension}-dimensional vectors; "
                f"the configuration expects {config.dimension}"
            )
        if encoder.max_seq_length != config.max_seq_length:
            raise EmbeddingError(
                f"the model window is {encoder.max_seq_length} tokens; "
                f"the configuration expects {config.max_seq_length}"
            )
        self._config = config
        self._encoder = encoder

    @classmethod
    def load(
        cls,
        config: EmbeddingConfig,
        *,
        loader: Callable[[EmbeddingConfig], TextEncoder] = load_sentence_transformer,
    ) -> EmbeddingService:
        started = time.perf_counter()
        service = cls(config, loader(config))
        logger.info(
            "embedding model %s@%s loaded on %s in %.1fs (dimension %d)",
            config.model_name,
            config.model_revision[:12],
            config.device,
            time.perf_counter() - started,
            config.dimension,
        )
        return service

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    def embed_passages(self, texts: Sequence[str]) -> Matrix:
        """Unit vectors for chunk texts, one row per text, in order."""
        return self._embed(texts, kind="passage", instruction=self._config.passage_instruction)

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        """Unit vectors for questions, one row per question, in order."""
        return self._embed(texts, kind="query", instruction=self._config.query_instruction)

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self.embed_queries([text])[0]
        return vector

    def _embed(self, texts: Sequence[str], *, kind: str, instruction: str) -> Matrix:
        if isinstance(texts, str):
            raise TypeError("expected a sequence of texts, not a single string")
        if not texts:
            return np.zeros((0, self._config.dimension), dtype=np.float32)
        blank = [index for index, text in enumerate(texts) if not text.strip()]
        if blank:
            raise ValueError(f"{len(blank)} empty {kind} text(s) at positions {blank[:10]}")
        formatted = [instruction + text for text in texts]
        limit = self._config.max_seq_length
        lengths = self._encoder.count_tokens(formatted)
        too_long = [(index, tokens) for index, tokens in enumerate(lengths) if tokens > limit]
        if too_long:
            raise InputTooLongError(kind, too_long, limit)
        raw = self._encoder.encode(formatted, self._config.batch_size)
        return normalized(raw, rows=len(formatted), dimension=self._config.dimension)


def normalized(raw: NDArray[Any], *, rows: int, dimension: int) -> Matrix:
    """Check the model output and scale every row to unit length (float32)."""
    vectors = np.asarray(raw, dtype=np.float32)
    if vectors.shape != (rows, dimension):
        raise EmbeddingError(f"model returned shape {vectors.shape}; expected {(rows, dimension)}")
    if not np.isfinite(vectors).all():
        raise EmbeddingError("model returned non-finite values (NaN or infinity)")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms < MIN_NORM).any():
        raise EmbeddingError("model returned a zero-length vector")
    result: Matrix = (vectors / norms).astype(np.float32)
    return result
