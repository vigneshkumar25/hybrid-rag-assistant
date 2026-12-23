"""Load the chunks and their vectors into the ChromaDB index (M6, D-024).

Reads ``data/processed/chunks.jsonl`` (M4) and ``data/processed/embeddings.npz`` (M5) and
makes the collection configured in ``config/vector_store.json`` equal to them, through the
repository shared with the backend (``backend/app/repositories/chroma_repository.py``):

* new chunk IDs are added, and records whose text, metadata or vector changed are
  replaced. Both are one upsert keyed by ``chunk_id``, so a chunk is never stored twice;
* records whose chunk no longer exists are deleted;
* unchanged records are not written. A second run with the same inputs writes nothing.

Every run then verifies the index:
* the record count equals the chunk count;
* every stored record hash equals the expected one;
* every chunk is found first when searching with its own vector ("self-retrieval"). This
  proves that each vector is stored under the right ID.

Only then is the collection marked complete. The backend refuses an index that is not
(``check_ready``).

The index is tied to the embedding configuration (its passage fingerprint) and to the
HNSW settings. If either changed, the run stops and asks for ``--rebuild``, which deletes
the ChromaDB folder (after checking that it holds only ChromaDB's files and this
collection) and builds it again. The embedding model is never loaded: the vectors come
from ``embeddings.npz``.

Run from the repository root:

    python -m ingestion.indexer            # incremental
    python -m ingestion.indexer --rebuild  # delete the index and build it again

Writes ``data/processed/index_report.json``.

Exit codes:
* 0: success;
* 1: the index could not be updated, or failed verification (it is then marked
  incomplete);
* 2: invalid configuration or input, or the index needs ``--rebuild``.

Logs contain counts, timings and chunk IDs, never chunk text.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.repositories.chroma_repository import DEFAULT_CONFIG as DEFAULT_STORE_CONFIG
from backend.app.repositories.chroma_repository import (
    DISTANCE,
    INDEX_SCHEMA_VERSION,
    SYNC_COMPLETE,
    SYNC_IN_PROGRESS,
    ChromaRepository,
    ChunkMetadata,
    ChunkRecord,
    ClientFactory,
    IndexInfo,
    VectorStoreConfig,
    VectorStoreConfigError,
    VectorStoreError,
    collection_digest,
    open_client,
    remove_store,
)
from backend.app.repositories.chroma_repository import load_config as load_store_config
from backend.app.services.embedding_service import DEFAULT_CONFIG as DEFAULT_EMBEDDING_CONFIG
from backend.app.services.embedding_service import (
    EmbeddingConfig,
    EmbeddingConfigError,
    Vector,
)
from backend.app.services.embedding_service import load_config as load_embedding_config
from ingestion.chunker import CHUNK_SCHEMA_VERSION
from ingestion.chunker import DEFAULT_OUTPUT as DEFAULT_CHUNKS
from ingestion.embedder import DEFAULT_OUTPUT as DEFAULT_EMBEDDINGS
from ingestion.embedder import read_store
from ingestion.file_utils import atomic_write, json_bytes, sha256_digest, utc_now
from ingestion.logging_setup import configure_cli_logging

logger = logging.getLogger(__name__)

INDEXER_VERSION = 1
DEFAULT_REPORT = Path("data/processed/index_report.json")
SEARCH_SLICE = 256  # query vectors per self-retrieval call
EXAMPLES = 20  # chunk IDs listed per change type in the report
_NOT_METADATA = ("schema_version", "chunk_id", "content")


def load_records(path: Path, vectors: Mapping[str, Vector]) -> list[ChunkRecord]:
    """The chunker's output joined with the embedding store, checked line by line."""
    records: list[ChunkRecord] = []
    seen: set[str] = set()
    without_vector: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"line {number}: not valid JSON ({exc})") from exc
        if not isinstance(data, dict):
            raise ValueError(f"line {number}: not a JSON object")
        if data.get("schema_version") != CHUNK_SCHEMA_VERSION:
            raise ValueError(
                f"line {number}: chunk schema_version {data.get('schema_version')!r}, "
                f"expected {CHUNK_SCHEMA_VERSION}; re-run python -m ingestion.chunker"
            )
        chunk_id, content = data.get("chunk_id"), data.get("content")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"line {number}: chunk_id is missing or not a string")
        if not isinstance(content, str):
            raise ValueError(f"line {number}: content is missing or not a string")
        if chunk_id in seen:
            raise ValueError(f"line {number}: duplicate chunk_id {chunk_id}")
        seen.add(chunk_id)
        try:
            fields = {key: value for key, value in data.items() if key not in _NOT_METADATA}
            chunk_metadata = ChunkMetadata.from_mapping(fields)
            vector = vectors.get(chunk_metadata.content_hash)
            if vector is None:
                without_vector.append(chunk_id)
                continue
            records.append(ChunkRecord(chunk_id, content, chunk_metadata, vector))
        except ValueError as exc:
            raise ValueError(f"line {number} ({chunk_id}): {exc}") from exc
    if without_vector:
        raise ValueError(
            f"{len(without_vector)} chunk(s) have no vector in the embedding store "
            f"(first: {without_vector[0]}); run python -m ingestion.embedder"
        )
    return records


@dataclass(frozen=True)
class SyncPlan:
    add: list[str]
    update: list[str]
    delete: list[str]
    unchanged: int

    @property
    def changes(self) -> int:
        return len(self.add) + len(self.update) + len(self.delete)


def plan_sync(desired: Mapping[str, str], existing: Mapping[str, str]) -> SyncPlan:
    """What must be written so that the index (``existing``) equals ``desired``.

    Both map chunk_id to record hash.
    """
    add = sorted(chunk_id for chunk_id in desired if chunk_id not in existing)
    update = sorted(
        chunk_id
        for chunk_id in desired
        if chunk_id in existing and existing[chunk_id] != desired[chunk_id]
    )
    delete = sorted(chunk_id for chunk_id in existing if chunk_id not in desired)
    return SyncPlan(add, update, delete, unchanged=len(desired) - len(add) - len(update))


@dataclass(frozen=True)
class Verification:
    records: int
    expected: int
    hashes_match: bool
    self_found: int  # chunks found first by their own vector
    problems: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.problems


def self_retrieval_failures(
    repository: ChromaRepository, records: Sequence[ChunkRecord]
) -> list[str]:
    """IDs of chunks whose own vector does not find them first.

    A chunk with the same text has the same vector, so finding it instead also counts.
    """
    failures: list[str] = []
    for start in range(0, len(records), SEARCH_SLICE):
        batch = records[start : start + SEARCH_SLICE]
        results = repository.search_many(np.stack([r.embedding for r in batch]), top_k=1)
        for record, hits in zip(batch, results, strict=True):
            top = hits[0] if hits else None
            if top is None or (
                top.chunk_id != record.chunk_id
                and top.metadata.content_hash != record.metadata.content_hash
            ):
                failures.append(record.chunk_id)
    return failures


def verify(
    repository: ChromaRepository, records: Sequence[ChunkRecord], desired: Mapping[str, str]
) -> Verification:
    problems: list[str] = []
    count = repository.count()
    if count != len(desired):
        problems.append(f"the index holds {count} records, expected {len(desired)}")
    stored = repository.record_hashes()
    differing = sorted(
        chunk_id for chunk_id in desired if stored.get(chunk_id) != desired[chunk_id]
    )
    extra = sorted(set(stored) - set(desired))
    if differing:
        problems.append(
            f"{len(differing)} record(s) differ from the inputs (first: {differing[0]})"
        )
    if extra:
        problems.append(f"{len(extra)} record(s) have no chunk (first: {extra[0]})")
    failures = self_retrieval_failures(repository, records)
    if failures:
        problems.append(
            f"{len(failures)} chunk(s) are not found first by their own vector "
            f"(first: {failures[0]})"
        )
    return Verification(
        records=count,
        expected=len(desired),
        hashes_match=not differing and not extra,
        self_found=len(records) - len(failures),
        problems=tuple(problems),
    )


@dataclass
class IndexRun:
    mode: str  # "created", "rebuilt" or "incremental"
    plan: SyncPlan
    verification: Verification
    digest: str
    write_seconds: float
    verify_seconds: float
    wrote_metadata: bool = field(default=False)


def sync_index(repository: ChromaRepository, records: Sequence[ChunkRecord], mode: str) -> IndexRun:
    """Makes the collection equal to ``records``, verifies it, then marks it complete."""
    info = repository.info()
    desired = {record.chunk_id: record.record_hash() for record in records}
    digest = collection_digest(desired)
    plan = plan_sync(desired, repository.record_hashes())
    logger.info(
        "plan: add=%d update=%d delete=%d unchanged=%d",
        len(plan.add),
        len(plan.update),
        len(plan.delete),
        plan.unchanged,
    )
    wrote_metadata = False
    started = time.perf_counter()
    if plan.changes:
        if info.sync_state != SYNC_IN_PROGRESS:
            # Marked first: if this run stops half-way, the backend sees an incomplete index.
            in_progress = info.with_state(
                SYNC_IN_PROGRESS, record_count=info.record_count, digest=info.collection_digest
            )
            repository.set_info(in_progress)
            wrote_metadata = True
        by_id = {record.chunk_id: record for record in records}
        repository.upsert([by_id[chunk_id] for chunk_id in plan.add + plan.update])
        repository.delete(plan.delete)
    write_seconds = time.perf_counter() - started

    started = time.perf_counter()
    verification = verify(repository, records, desired)
    verify_seconds = time.perf_counter() - started
    current = repository.info()
    if verification.passed:
        final = current.with_state(SYNC_COMPLETE, record_count=len(desired), digest=digest)
    else:
        final = current.with_state(
            SYNC_IN_PROGRESS, record_count=current.record_count, digest=current.collection_digest
        )
    if final != current:
        repository.set_info(final)
        wrote_metadata = True
    return IndexRun(
        mode=mode,
        plan=plan,
        verification=verification,
        digest=digest,
        write_seconds=write_seconds,
        verify_seconds=verify_seconds,
        wrote_metadata=wrote_metadata,
    )


def _chromadb_version() -> str | None:
    try:
        return metadata.version("chromadb")
    except metadata.PackageNotFoundError:
        return None


def build_report(
    run: IndexRun,
    *,
    store: VectorStoreConfig,
    embedding: EmbeddingConfig,
    inputs: Mapping[str, Any],
    generated_at: str,
) -> dict[str, Any]:
    plan, check = run.plan, run.verification
    return {
        "generated_at": generated_at,
        "indexer_version": INDEXER_VERSION,
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "mode": run.mode,
        "store": {
            "persist_directory": Path(store.persist_directory).as_posix(),
            "collection_name": store.collection_name,
            "distance": DISTANCE,
            "hnsw": store.hnsw(),
            "chromadb": _chromadb_version(),
        },
        "embedding": embedding.model_info(),
        "inputs": dict(inputs),
        "counts": {
            "chunks": check.expected,
            "added": len(plan.add),
            "updated": len(plan.update),
            "deleted": len(plan.delete),
            "unchanged": plan.unchanged,
            "records": check.records,
        },
        "examples": {
            "added": plan.add[:EXAMPLES],
            "updated": plan.update[:EXAMPLES],
            "deleted": plan.delete[:EXAMPLES],
        },
        "verification": {
            "passed": check.passed,
            "record_count_matches": check.records == check.expected,
            "record_hashes_match": check.hashes_match,
            "self_retrieval": {"found_first": check.self_found, "of": check.expected},
            "problems": list(check.problems),
        },
        "sync_state": SYNC_COMPLETE if check.passed else SYNC_IN_PROGRESS,
        "collection_digest": run.digest,
        "timing": {
            "write_seconds": round(run.write_seconds, 2),
            "verify_seconds": round(run.verify_seconds, 2),
        },
    }


def main(argv: Sequence[str] | None = None, *, client_factory: ClientFactory = open_client) -> int:
    parser = argparse.ArgumentParser(description="Load chunks and vectors into the index.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--embedding-config", type=Path, default=DEFAULT_EMBEDDING_CONFIG)
    parser.add_argument("--config", type=Path, default=DEFAULT_STORE_CONFIG)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--rebuild", action="store_true", help="delete the index and build it again"
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    configure_cli_logging(args.log_level)

    try:
        embedding = load_embedding_config(args.embedding_config)
        store = load_store_config(args.config)
    except (EmbeddingConfigError, VectorStoreConfigError) as exc:
        logger.error("invalid configuration: %s", exc)
        return 2
    for path, step in ((args.chunks, "chunker"), (args.embeddings, "embedder")):
        if not path.exists():
            logger.error("%s does not exist; run python -m ingestion.%s first", path, step)
            return 2
    vectors, status = read_store(args.embeddings, embedding)
    if status != "used":
        logger.error(
            "cannot use the vectors in %s (%s); run python -m ingestion.embedder",
            args.embeddings,
            status,
        )
        return 2
    try:
        records = load_records(args.chunks, vectors)
    except ValueError as exc:
        logger.error("invalid chunks %s: %s", args.chunks, exc)
        return 2
    if not records:
        logger.error("%s contains no chunks", args.chunks)
        return 2

    removed = False
    if args.rebuild:
        try:
            removed = remove_store(store, client_factory=client_factory)
        except VectorStoreError as exc:
            logger.error("cannot rebuild: %s", exc)
            return 2
    try:
        with ChromaRepository.open(store, client_factory=client_factory) as repository:
            if repository.exists():
                try:
                    info = repository.info()
                    problem = info.problem(embedding) or repository.hnsw_problem()
                except VectorStoreError as exc:
                    problem = str(exc)
                if problem:
                    logger.error("%s; run python -m ingestion.indexer --rebuild", problem)
                    return 2
                mode = "incremental"
            else:
                repository.create(IndexInfo.for_embedding(embedding))
                mode = "rebuilt" if removed else "created"
            run = sync_index(repository, records, mode)
    except VectorStoreError as exc:
        logger.error("index update failed: %s", exc)
        return 1

    report = build_report(
        run,
        store=store,
        embedding=embedding,
        inputs={
            "chunks": args.chunks.as_posix(),
            "chunks_sha256": sha256_digest(args.chunks.read_bytes()),
            "embeddings": args.embeddings.as_posix(),
            "embeddings_sha256": sha256_digest(args.embeddings.read_bytes()),
        },
        generated_at=utc_now(),
    )
    atomic_write(args.report, json_bytes(report))
    check = run.verification
    logger.info(
        "mode=%s chunks=%d added=%d updated=%d deleted=%d unchanged=%d records=%d "
        "self_retrieval=%d/%d",
        run.mode,
        check.expected,
        len(run.plan.add),
        len(run.plan.update),
        len(run.plan.delete),
        run.plan.unchanged,
        check.records,
        check.self_found,
        check.expected,
    )
    if not check.passed:
        for problem in check.problems:
            logger.error("verification failed: %s", problem)
        logger.error("the index is marked incomplete; see %s", args.report)
        return 1
    logger.info("index %s is complete; wrote %s", store.collection_name, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
