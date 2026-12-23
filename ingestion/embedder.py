"""Embed chunk texts for the vector index (M5).

Reads ``data/processed/chunks.jsonl`` (M4) and embeds each distinct chunk text with the
shared ``EmbeddingService`` (``backend/app/services/embedding_service.py``), which the
backend also uses for questions: same model, same revision, same text formatting (D-021).
Writes:

* ``data/processed/embeddings.npz``: the vector store, mapping content_hash to a vector.
  It is also the cache.
* ``data/processed/embedding_report.json``: model, versions, counts and timings.

Cache. A vector is keyed by its chunk's ``content_hash``. It is reused when the content is
unchanged and the store was built with the same passage fingerprint: model name, pinned
revision, dimension, window and passage instruction. Changing any of those invalidates
every vector. Unchanged chunks are never embedded again; if every chunk is cached, the
model is not even loaded. Vectors for texts that no longer exist are dropped.

The store is read with ``allow_pickle=False``, so a tampered file cannot run code. An
unreadable or inconsistent store is ignored with a warning, and everything is recomputed:
the store can always be rebuilt from the chunks.

Run from the repository root:

    python -m ingestion.embedder            # incremental
    python -m ingestion.embedder --rebuild  # ignore the cache

Exit codes: 0 success; 1 embedding failed (nothing written); 2 invalid configuration or
input, or the model could not be loaded.
Logs contain counts, timings and chunk IDs, never chunk text.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.app.services.embedding_service import (
    DEFAULT_CONFIG,
    EmbeddingConfig,
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingService,
    library_versions,
    load_config,
)
from ingestion.chunker import CHUNK_SCHEMA_VERSION, ChunkingConfig, ConfigError
from ingestion.chunker import DEFAULT_CONFIG as DEFAULT_CHUNKING_CONFIG
from ingestion.chunker import DEFAULT_OUTPUT as DEFAULT_CHUNKS
from ingestion.chunker import load_config as load_chunking_config
from ingestion.file_utils import atomic_write, json_bytes, sha256_digest, utc_now
from ingestion.logging_setup import configure_cli_logging

logger = logging.getLogger(__name__)

EMBEDDER_VERSION = 1
STORE_SCHEMA_VERSION = 1
DEFAULT_OUTPUT = Path("data/processed/embeddings.npz")
DEFAULT_REPORT = Path("data/processed/embedding_report.json")
PROGRESS_SLICE = 128  # texts per embedding call; one progress line each
NORM_TOLERANCE = 1e-3  # stored vectors must be unit length within this
SPECIAL_TOKENS = 2  # [CLS] and [SEP]: in the model window, not in chunk token counts

_CONTENT_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_HASH_DTYPE = "<U71"  # "sha256:" + 64 hex characters

Vector = NDArray[np.float32]


class ModelLoadError(RuntimeError):
    """The embedding model could not be loaded (network, cache, files or configuration)."""


@dataclass(frozen=True)
class ChunkText:
    chunk_id: str
    content_hash: str
    token_count: int
    content: str


def _field(record: Mapping[str, Any], name: str, kind: type, number: int) -> Any:
    value = record.get(name)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ValueError(f"line {number}: field {name!r} is missing or not a {kind.__name__}")
    return value


def load_chunks(path: Path) -> list[ChunkText]:
    """Chunks from the chunker's output, checked: schema, unique IDs, hashes match content."""
    chunks: list[ChunkText] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"line {number}: not a JSON object")
        if record.get("schema_version") != CHUNK_SCHEMA_VERSION:
            raise ValueError(
                f"line {number}: chunk schema_version {record.get('schema_version')!r}, "
                f"expected {CHUNK_SCHEMA_VERSION}; re-run python -m ingestion.chunker"
            )
        chunk = ChunkText(
            chunk_id=_field(record, "chunk_id", str, number),
            content_hash=_field(record, "content_hash", str, number),
            token_count=_field(record, "token_count", int, number),
            content=_field(record, "content", str, number),
        )
        if chunk.chunk_id in seen:
            raise ValueError(f"line {number}: duplicate chunk_id {chunk.chunk_id}")
        seen.add(chunk.chunk_id)
        if sha256_digest(chunk.content.encode("utf-8")) != chunk.content_hash:
            raise ValueError(
                f"line {number}: content_hash does not match the content of {chunk.chunk_id}; "
                "re-run python -m ingestion.chunker"
            )
        chunks.append(chunk)
    return chunks


def check_models_agree(chunking: ChunkingConfig, embedding: EmbeddingConfig) -> None:
    """Chunk sizes are only meaningful for the tokenizer they were measured with."""
    chunked_with = f"{chunking.tokenizer_model}@{chunking.tokenizer_revision}"
    embedded_with = f"{embedding.model_name}@{embedding.model_revision}"
    if chunked_with != embedded_with:
        raise EmbeddingConfigError(
            f"chunks were sized with {chunked_with} but the embedding model is {embedded_with}; "
            "config/chunking.json and config/embedding.json must name the same model and revision"
        )
    if chunking.max_chunk_tokens + SPECIAL_TOKENS > embedding.max_seq_length:
        raise EmbeddingConfigError(
            f"max_chunk_tokens {chunking.max_chunk_tokens} plus {SPECIAL_TOKENS} special tokens "
            f"exceeds the model window of {embedding.max_seq_length} tokens"
        )


def store_arrays(vectors: Mapping[str, Vector], dimension: int) -> tuple[list[str], Vector]:
    """Content hashes in sorted order and the matching (n, dimension) float32 matrix."""
    hashes = sorted(vectors)
    if not hashes:
        return [], np.zeros((0, dimension), dtype=np.float32)
    return hashes, np.stack([vectors[h] for h in hashes]).astype(np.float32)


def store_bytes(vectors: Mapping[str, Vector], config: EmbeddingConfig) -> bytes:
    hashes, matrix = store_arrays(vectors, config.dimension)
    buffer = io.BytesIO()
    np.savez(
        buffer,
        schema_version=np.array(STORE_SCHEMA_VERSION, dtype=np.int64),
        fingerprint=np.array(config.passage_fingerprint()),
        model_info=np.array(json.dumps(config.model_info(), sort_keys=True)),
        content_hashes=np.array(hashes, dtype=_HASH_DTYPE),
        vectors=matrix,
    )
    return buffer.getvalue()


def _store_problem(hashes: NDArray[Any], vectors: NDArray[Any], dimension: int) -> str | None:
    if hashes.ndim != 1 or hashes.dtype.kind != "U":
        return "content_hashes is not a list of strings"
    if vectors.dtype != np.float32 or vectors.shape != (len(hashes), dimension):
        return f"vectors have shape {vectors.shape} and type {vectors.dtype}"
    if len(set(hashes.tolist())) != len(hashes):
        return "duplicate content hashes"
    if not all(_CONTENT_HASH.fullmatch(h) for h in hashes.tolist()):
        return "malformed content hash"
    if not np.isfinite(vectors).all():
        return "non-finite values"
    if len(vectors) and np.abs(np.linalg.norm(vectors, axis=1) - 1).max() > NORM_TOLERANCE:
        return "vectors are not unit length"
    return None


def read_store(path: Path, config: EmbeddingConfig) -> tuple[dict[str, Vector], str]:
    """Cached vectors usable under ``config``, and a status for the report."""
    if not path.exists():
        return {}, "missing"
    try:
        with np.load(path, allow_pickle=False) as data:
            schema = int(data["schema_version"])
            fingerprint = data["fingerprint"].item()
            hashes = data["content_hashes"]
            vectors = data["vectors"]
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        logger.warning("ignoring unreadable store %s (%s); recomputing", path, type(exc).__name__)
        return {}, f"unreadable ({type(exc).__name__})"
    if schema != STORE_SCHEMA_VERSION:
        return {}, f"store schema {schema} replaced by {STORE_SCHEMA_VERSION}"
    if fingerprint != config.passage_fingerprint():
        logger.info("model settings changed since %s was written; recomputing all", path)
        return {}, "model settings changed"
    problem = _store_problem(hashes, vectors, config.dimension)
    if problem:
        logger.warning("ignoring invalid store %s (%s); recomputing", path, problem)
        return {}, f"invalid ({problem})"
    return {str(h): vectors[i] for i, h in enumerate(hashes.tolist())}, "used"


@dataclass
class EmbeddingRun:
    vectors: dict[str, Vector]  # exactly the current distinct chunk texts
    chunks: int
    unique_texts: int
    reused: int
    computed: int
    dropped: int  # cached vectors whose text no longer exists
    load_seconds: float | None = None
    embed_seconds: float | None = None


def embed_chunks(
    chunks: Sequence[ChunkText],
    cached: Mapping[str, Vector],
    load_service: Callable[[], EmbeddingService],
) -> EmbeddingRun:
    """Reuse cached vectors; embed the rest in batches. Each distinct text is embedded once."""
    texts: dict[str, str] = {}
    for chunk in chunks:
        texts.setdefault(chunk.content_hash, chunk.content)
    vectors = {h: cached[h] for h in texts if h in cached}
    missing = [h for h in texts if h not in cached]
    run = EmbeddingRun(
        vectors=vectors,
        chunks=len(chunks),
        unique_texts=len(texts),
        reused=len(vectors),
        computed=len(missing),
        dropped=sum(1 for h in cached if h not in texts),
    )
    if not missing:
        logger.info("all %d chunk texts are cached; the model is not loaded", len(texts))
        return run
    started = time.perf_counter()
    service = load_service()
    run.load_seconds = time.perf_counter() - started
    logger.info(
        "embedding %d chunk texts (%d reused from the cache, batch size %d)",
        len(missing),
        run.reused,
        service.config.batch_size,
    )
    started = time.perf_counter()
    for start in range(0, len(missing), PROGRESS_SLICE):
        part = missing[start : start + PROGRESS_SLICE]
        matrix = service.embed_passages([texts[h] for h in part])
        vectors.update(zip(part, matrix, strict=True))
        logger.info("embedded %d/%d", start + len(part), len(missing))
    run.embed_seconds = time.perf_counter() - started
    return run


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def build_report(
    run: EmbeddingRun,
    config: EmbeddingConfig,
    *,
    chunks: Sequence[ChunkText],
    cache_status: str,
    inputs: Mapping[str, Any],
    output: Mapping[str, Any],
    generated_at: str,
) -> dict[str, Any]:
    _, matrix = store_arrays(run.vectors, config.dimension)
    norms = np.linalg.norm(matrix, axis=1) if len(matrix) else np.zeros(0)
    largest = max(chunk.token_count for chunk in chunks) + SPECIAL_TOKENS
    rate = run.computed / run.embed_seconds if run.embed_seconds else None
    return {
        "generated_at": generated_at,
        "embedder_version": EMBEDDER_VERSION,
        "store_schema_version": STORE_SCHEMA_VERSION,
        "model": config.model_info(),
        "runtime": {
            "device": config.device,
            "batch_size": config.batch_size,
            "libraries": library_versions(),
        },
        "inputs": dict(inputs),
        "counts": {
            "chunks": run.chunks,
            "unique_texts": run.unique_texts,
            "vectors": len(run.vectors),
        },
        "cache": {
            "status": cache_status,
            "reused": run.reused,
            "computed": run.computed,
            "dropped": run.dropped,
        },
        "tokens": {
            "largest_chunk_with_special_tokens": largest,
            "model_window": config.max_seq_length,
        },
        "timing": {
            "model_loaded": run.load_seconds is not None,
            "load_seconds": _seconds(run.load_seconds),
            "embed_seconds": _seconds(run.embed_seconds),
            "texts_per_second": None if rate is None else round(rate, 1),
        },
        "vectors": {
            "dtype": "float32",
            "shape": list(matrix.shape),
            "norm_min": round(float(norms.min()), 6) if len(norms) else None,
            "norm_max": round(float(norms.max()), 6) if len(norms) else None,
        },
        "output": dict(output),
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    service_factory: Callable[[EmbeddingConfig], EmbeddingService] = EmbeddingService.load,
) -> int:
    parser = argparse.ArgumentParser(description="Embed chunk texts for the vector index.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--chunking-config", type=Path, default=DEFAULT_CHUNKING_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--rebuild", action="store_true", help="ignore cached vectors")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)

    try:
        config = load_config(args.config)
        check_models_agree(load_chunking_config(args.chunking_config), config)
    except (EmbeddingConfigError, ConfigError) as exc:
        logger.error("invalid configuration: %s", exc)
        return 2
    if not args.chunks.exists():
        logger.error("no chunks at %s; run python -m ingestion.chunker first", args.chunks)
        return 2
    try:
        chunks = load_chunks(args.chunks)
    except ValueError as exc:
        logger.error("invalid chunks %s: %s", args.chunks, exc)
        return 2
    if not chunks:
        logger.error("%s contains no chunks", args.chunks)
        return 2

    if args.rebuild:
        cached: dict[str, Vector] = {}
        cache_status = "rebuild requested"
    else:
        cached, cache_status = read_store(args.out, config)

    def load_service() -> EmbeddingService:
        try:
            return service_factory(config)
        except Exception as exc:  # noqa: BLE001 - network, cache, file or library errors
            raise ModelLoadError(f"{type(exc).__name__}: {exc}") from exc

    try:
        run = embed_chunks(chunks, cached, load_service)
    except ModelLoadError as exc:
        logger.error(
            "cannot load the embedding model %s@%s: %s",
            config.model_name,
            config.model_revision[:12],
            exc,
        )
        return 2
    except (EmbeddingError, ValueError) as exc:
        logger.error("embedding failed; nothing written: %s", exc)
        return 1

    data = store_bytes(run.vectors, config)
    atomic_write(args.out, data)
    report = build_report(
        run,
        config,
        chunks=chunks,
        cache_status=cache_status,
        inputs={
            "chunks": args.chunks.as_posix(),
            "chunks_sha256": sha256_digest(args.chunks.read_bytes()),
            "config": args.config.as_posix(),
        },
        output={"path": args.out.as_posix(), "sha256": sha256_digest(data)},
        generated_at=utc_now(),
    )
    atomic_write(args.report, json_bytes(report))
    logger.info("wrote %s and %s", args.out, args.report)
    logger.info(
        "chunks=%d unique_texts=%d reused=%d computed=%d dropped=%d cache=%s",
        run.chunks,
        run.unique_texts,
        run.reused,
        run.computed,
        run.dropped,
        cache_status,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
