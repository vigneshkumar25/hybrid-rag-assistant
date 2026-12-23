"""ChromaDB repository: the only code that talks to the vector database (M6, D-024).

Shared like the embedding service (D-021): ingestion (``ingestion/indexer.py``) writes the
index and the backend (M7/M8) searches it. Nothing else imports chromadb, so the storage
engine can change (for example to a Chroma server in Docker, M10) without touching the
callers, which only ever see the dataclasses defined here.

Storage. Embedded mode (``PersistentClient``): one SQLite file plus one HNSW index folder
per collection, under ``persist_directory``. No server is started and no network port is
opened. Telemetry is turned off. No Chroma embedding function is configured: every vector
comes from the embedding service, so Chroma never downloads or runs a model of its own.

Records. One record per chunk, keyed by its stable ``chunk_id`` (D-019). A record holds
the chunk text (Chroma's "document"), its unit vector, its metadata (``ChunkMetadata``:
citation fields and filter fields) and a ``record_hash`` of all three, which lets ingestion
skip unchanged records. Chroma rejects empty lists and drops ``None`` values, so both are
left out on write and restored on read. Lists are stored as Chroma lists, so they can be
filtered with ``$contains``.

Similarity. The collection uses cosine distance: ``distance = 1 - cos(q, d)``. The vectors
are unit length, so ``cos(q, d)`` is their dot product, and ``similarity = 1 - distance``
lies between -1 and 1 (higher is more similar).

Index identity. The collection metadata (``IndexInfo``) records the passage fingerprint of
the embedding configuration: model, revision, dimension, window and passage instruction.
``check_ready`` refuses an index built under another fingerprint, because its vectors
cannot be compared with query vectors. It also refuses one whose last update did not
complete.

Importing this module is cheap: chromadb (about 1 s) is imported when a client is opened.
Nothing here logs chunk text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
from numpy.typing import NDArray

from backend.app.services.embedding_service import EmbeddingConfig

if TYPE_CHECKING:
    from chromadb.api.client import Client
    from chromadb.api.models.Collection import Collection

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("config/vector_store.json")
INDEX_SCHEMA_VERSION = 1  # layout of records and collection metadata defined here
DISTANCE = "cosine"  # consistent with unit vectors (D-020); not configurable
SYNC_COMPLETE = "complete"
SYNC_IN_PROGRESS = "in_progress"
MAX_TOP_K = 100
MAX_FILTER_VALUES = 50
MAX_WRITE_BATCH = 5000  # ChromaDB 1.5.9 accepts at most 5461 records per call
READ_PAGE = 1000
NORM_TOLERANCE = 1e-3
RECORD_HASH_KEY = "record_hash"

_COLLECTION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]")  # Chroma's rule
_CONTENT_HASH = re.compile(r"sha256:[0-9a-f]{64}")
# What ChromaDB itself creates in its folder; --rebuild deletes nothing else.
_STORE_FILE = re.compile(r"chroma\.sqlite3(-wal|-shm|-journal)?")
_STORE_DIR = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_CONFIG_INT_FIELDS = frozenset(
    {"hnsw_ef_construction", "hnsw_ef_search", "hnsw_max_neighbors", "write_batch_size"}
)

Vector = NDArray[np.float32]
Matrix = NDArray[np.float32]
ClientFactory = Callable[[Path], "Client"]


class VectorStoreConfigError(ValueError):
    """The vector store configuration is invalid."""


class VectorStoreError(RuntimeError):
    """The vector store could not be read or written."""


class IndexNotReadyError(VectorStoreError):
    """The index is missing, was built for other embeddings, or its last update failed."""


# -- configuration -------------------------------------------------------------------------


@dataclass(frozen=True)
class VectorStoreConfig:
    persist_directory: str  # relative to the working directory (the repository root)
    collection_name: str
    hnsw_ef_construction: int
    hnsw_ef_search: int
    hnsw_max_neighbors: int
    write_batch_size: int

    def __post_init__(self) -> None:
        if not self.persist_directory.strip():
            raise VectorStoreConfigError("persist_directory must not be empty")
        if not _COLLECTION_NAME.fullmatch(self.collection_name):
            raise VectorStoreConfigError(
                "collection_name must be 3-512 characters from [A-Za-z0-9._-], "
                "starting and ending with a letter or digit"
            )
        for name in ("hnsw_ef_construction", "hnsw_ef_search"):
            if getattr(self, name) < 1:
                raise VectorStoreConfigError(f"{name} must be positive")
        if self.hnsw_max_neighbors < 2:
            raise VectorStoreConfigError("hnsw_max_neighbors must be at least 2")
        if not 1 <= self.write_batch_size <= MAX_WRITE_BATCH:
            raise VectorStoreConfigError(
                f"write_batch_size must be between 1 and {MAX_WRITE_BATCH}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VectorStoreConfig:
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - names - {"notes"})
        if unknown:
            raise VectorStoreConfigError(f"unknown keys: {', '.join(unknown)}")
        missing = sorted(names - set(data))
        if missing:
            raise VectorStoreConfigError(f"missing keys: {', '.join(missing)}")
        for name in sorted(names):
            value = data[name]
            if name in _CONFIG_INT_FIELDS:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise VectorStoreConfigError(f"{name} must be an integer")
            elif not isinstance(value, str):
                raise VectorStoreConfigError(f"{name} must be a string")
        return cls(**{name: data[name] for name in names})

    @property
    def path(self) -> Path:
        return Path(self.persist_directory)

    def hnsw(self) -> dict[str, Any]:
        """The collection's HNSW configuration as ChromaDB expects it."""
        return {
            "space": DISTANCE,
            "ef_construction": self.hnsw_ef_construction,
            "ef_search": self.hnsw_ef_search,
            "max_neighbors": self.hnsw_max_neighbors,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: Path = DEFAULT_CONFIG) -> VectorStoreConfig:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise VectorStoreConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise VectorStoreConfigError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise VectorStoreConfigError(f"{path} must contain a JSON object")
    return VectorStoreConfig.from_dict(data)


# -- records -------------------------------------------------------------------------------

_STR_FIELDS = (
    "doc_id",
    "section_id",
    "source_url",
    "section_url",
    "page_title",
    "category",
    "category_label",
    "section_heading",
    "content_hash",
)
_OPTIONAL_STR_FIELDS = ("parent_heading",)
_INT_FIELDS = ("chunk_index", "section_chunk_count", "token_count", "char_count")
_LIST_FIELDS = ("heading_path", "breadcrumbs", "api_names", "block_types", "flags")


@dataclass(frozen=True)
class ChunkMetadata:
    """A chunk's fields other than its ID and text (chunk schema 1, ingestion/chunker.py)."""

    doc_id: str
    section_id: str
    source_url: str
    section_url: str  # citation link: the page URL plus the section anchor
    page_title: str
    category: str
    category_label: str
    section_heading: str
    parent_heading: str | None
    heading_path: tuple[str, ...]
    breadcrumbs: tuple[str, ...]
    chunk_index: int
    section_chunk_count: int
    api_names: tuple[str, ...]
    block_types: tuple[str, ...]
    token_count: int
    char_count: int
    flags: tuple[str, ...]
    content_hash: str

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ChunkMetadata:
        """Strictly checked: exactly the known fields, each of the right type."""
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ValueError(f"unknown chunk fields: {', '.join(unknown)}")
        missing = sorted(names - set(data))
        if missing:
            raise ValueError(f"missing chunk fields: {', '.join(missing)}")
        values: dict[str, Any] = {}
        for name in _STR_FIELDS:
            if not isinstance(data[name], str):
                raise ValueError(f"chunk field {name!r} must be a string")
            values[name] = data[name]
        for name in _OPTIONAL_STR_FIELDS:
            if data[name] is not None and not isinstance(data[name], str):
                raise ValueError(f"chunk field {name!r} must be a string or null")
            values[name] = data[name]
        for name in _INT_FIELDS:
            value = data[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"chunk field {name!r} must be a non-negative integer")
            values[name] = value
        for name in _LIST_FIELDS:
            value = data[name]
            if not isinstance(value, list | tuple) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"chunk field {name!r} must be a list of strings")
            values[name] = tuple(value)
        if not _CONTENT_HASH.fullmatch(values["content_hash"]):
            raise ValueError("chunk field 'content_hash' must be 'sha256:' + 64 hex digits")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """The chunk-schema shape: lists as lists, ``parent_heading`` possibly None."""
        data = asdict(self)
        for name in _LIST_FIELDS:
            data[name] = list(data[name])
        return data

    def to_chroma(self) -> dict[str, str | int | list[str]]:
        """Chroma metadata: ``None`` and empty lists are omitted (Chroma cannot store them)."""
        stored: dict[str, str | int | list[str]] = {}
        for name, value in self.to_dict().items():
            if value is None or value == []:
                continue
            stored[name] = value
        return stored

    @classmethod
    def from_chroma(cls, stored: Mapping[str, Any]) -> ChunkMetadata:
        data = {name: value for name, value in stored.items() if name != RECORD_HASH_KEY}
        for name in _LIST_FIELDS:
            data.setdefault(name, [])
        for name in _OPTIONAL_STR_FIELDS:
            data.setdefault(name, None)
        return cls.from_mapping(data)


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, eq=False)
class ChunkRecord:
    """What the index stores for one chunk."""

    chunk_id: str
    content: str  # context line + chunk text: what was embedded and what the LLM will see
    metadata: ChunkMetadata
    embedding: Vector  # unit length, float32

    def __post_init__(self) -> None:
        if not self.chunk_id or not isinstance(self.chunk_id, str):
            raise ValueError("chunk_id must be a non-empty string")
        if not self.content.strip():
            raise ValueError(f"{self.chunk_id}: content is empty")
        if _sha256(self.content.encode("utf-8")) != self.metadata.content_hash:
            raise ValueError(f"{self.chunk_id}: content_hash does not match the content")

    def record_hash(self) -> str:
        """Changes when the text, any metadata field or the vector changes."""
        vector = np.ascontiguousarray(self.embedding, dtype="<f4")
        payload = {
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "content": self.content,
            "metadata": self.metadata.to_chroma(),
            "vector": _sha256(vector.tobytes()),
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return _sha256(encoded.encode("utf-8"))


def collection_digest(record_hashes: Mapping[str, str]) -> str:
    """One hash of the whole index content: equal digests mean equal indexes."""
    lines = "".join(
        f"{chunk_id}\t{record_hashes[chunk_id]}\n" for chunk_id in sorted(record_hashes)
    )
    return _sha256(lines.encode("utf-8"))


# -- collection metadata ---------------------------------------------------------------------


@dataclass(frozen=True)
class IndexInfo:
    """Stored as the collection's metadata."""

    index_schema_version: int
    distance: str
    model_name: str
    model_revision: str
    dimension: int
    passage_fingerprint: str
    sync_state: str  # SYNC_COMPLETE once an update passed verification
    record_count: int  # records after the last complete update
    collection_digest: str  # collection_digest() after the last complete update; "" before

    def __post_init__(self) -> None:
        if self.sync_state not in (SYNC_COMPLETE, SYNC_IN_PROGRESS):
            raise ValueError(f"unknown sync_state {self.sync_state!r}")

    @classmethod
    def for_embedding(
        cls,
        config: EmbeddingConfig,
        *,
        sync_state: str = SYNC_IN_PROGRESS,
        record_count: int = 0,
        collection_digest: str = "",
    ) -> IndexInfo:
        return cls(
            index_schema_version=INDEX_SCHEMA_VERSION,
            distance=DISTANCE,
            model_name=config.model_name,
            model_revision=config.model_revision,
            dimension=config.dimension,
            passage_fingerprint=config.passage_fingerprint(),
            sync_state=sync_state,
            record_count=record_count,
            collection_digest=collection_digest,
        )

    def with_state(self, sync_state: str, *, record_count: int, digest: str) -> IndexInfo:
        return IndexInfo(
            **{
                **asdict(self),
                "sync_state": sync_state,
                "record_count": record_count,
                "collection_digest": digest,
            }
        )

    def to_chroma(self) -> dict[str, str | int]:
        return asdict(self)

    @classmethod
    def from_chroma(cls, stored: Mapping[str, Any] | None) -> IndexInfo:
        data = dict(stored or {})
        names = {field.name for field in fields(cls)}
        missing = sorted(names - set(data))
        if missing:
            raise VectorStoreError(
                f"the collection metadata lacks {', '.join(missing)}: not created by this code"
            )
        try:
            return cls(**{name: data[name] for name in names})
        except (TypeError, ValueError) as exc:
            raise VectorStoreError(f"invalid collection metadata: {exc}") from exc

    def problem(self, config: EmbeddingConfig) -> str | None:
        """Why vectors from ``config`` cannot be compared with this index, or None."""
        if self.index_schema_version != INDEX_SCHEMA_VERSION:
            return (
                f"the index has schema {self.index_schema_version}, this code expects "
                f"{INDEX_SCHEMA_VERSION}"
            )
        if self.distance != DISTANCE:
            return f"the index uses {self.distance} distance, this code expects {DISTANCE}"
        if self.passage_fingerprint != config.passage_fingerprint():
            return (
                f"the index was built with {self.model_name}@{self.model_revision[:12]} "
                f"(dimension {self.dimension}, fingerprint {self.passage_fingerprint[:19]}); "
                f"the embedding configuration is {config.model_name}@"
                f"{config.model_revision[:12]} (dimension {config.dimension}, fingerprint "
                f"{config.passage_fingerprint()[:19]})"
            )
        return None


# -- search ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchFilter:
    """Restricts a search. Within a field any value matches; all given fields must match."""

    categories: tuple[str, ...] = ()
    doc_ids: tuple[str, ...] = ()
    api_names: tuple[str, ...] = ()
    block_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in fields(self):
            values = getattr(self, field.name)
            if not isinstance(values, tuple):
                raise ValueError(f"filter {field.name} must be a tuple of strings")
            if len(values) > MAX_FILTER_VALUES:
                raise ValueError(f"filter {field.name} has more than {MAX_FILTER_VALUES} values")
            if not all(isinstance(value, str) and value.strip() for value in values):
                raise ValueError(f"filter {field.name} must contain non-empty strings")

    def to_where(self) -> dict[str, Any] | None:
        conditions: list[dict[str, Any]] = []
        for key, values in (("category", self.categories), ("doc_id", self.doc_ids)):
            if values:
                conditions.append({key: {"$in": list(values)}})
        for key, values in (("api_names", self.api_names), ("block_types", self.block_types)):
            if values:
                parts = [{key: {"$contains": value}} for value in values]
                conditions.append(parts[0] if len(parts) == 1 else {"$or": parts})
        if not conditions:
            return None
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}


@dataclass(frozen=True)
class SearchHit:
    rank: int  # 1 = most similar
    chunk_id: str
    content: str
    metadata: ChunkMetadata
    distance: float  # cosine distance as ChromaDB reports it: 1 - similarity
    similarity: float  # cosine similarity of the query and chunk vectors, -1 to 1


@dataclass(frozen=True)
class Corpus:
    """Every stored chunk, for keyword search and fusion (Phase 2). Row i belongs to ids[i]."""

    ids: list[str]
    contents: list[str]
    metadata: list[ChunkMetadata]
    vectors: NDArray[np.float32]  # unit vectors, one row per chunk

    def matches(self, i: int, filters: SearchFilter | None) -> bool:
        """The same rule as SearchFilter.to_where, applied in Python."""
        if filters is None:
            return True
        meta = self.metadata[i]
        return (
            (not filters.categories or meta.category in filters.categories)
            and (not filters.doc_ids or meta.doc_id in filters.doc_ids)
            and (not filters.api_names or bool(set(filters.api_names) & set(meta.api_names)))
            and (not filters.block_types or bool(set(filters.block_types) & set(meta.block_types)))
        )


# -- repository ------------------------------------------------------------------------------


def open_client(persist_directory: Path) -> Client:
    """An embedded ChromaDB client: local files only, no server, telemetry off."""
    import chromadb  # noqa: PLC0415 - about 1 s; only when an index is opened
    from chromadb.config import Settings  # noqa: PLC0415

    settings = Settings(anonymized_telemetry=False, allow_reset=False)
    client = chromadb.PersistentClient(path=str(persist_directory), settings=settings)
    # Annotated as the abstract ClientAPI; the object is a Client, which adds close().
    return cast("Client", client)


@contextmanager
def _chroma_errors(action: str) -> Iterator[None]:
    """Report ChromaDB failures as VectorStoreError, with the action that failed."""
    try:
        yield
    except VectorStoreError:
        raise
    except Exception as exc:  # noqa: BLE001 - chromadb raises many types, including ValueError
        raise VectorStoreError(f"ChromaDB {action} failed: {type(exc).__name__}: {exc}") from exc


def _matrix(vectors: NDArray[Any], dimension: int, what: str) -> Matrix:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        raise ValueError(f"{what} must have shape (n, {dimension}), got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{what} contain NaN or infinite values")
    norms = np.linalg.norm(matrix, axis=1)
    if len(norms) and float(np.abs(norms - 1.0).max()) > NORM_TOLERANCE:
        raise ValueError(f"{what} must be unit length (D-020)")
    return matrix


class ChromaRepository:
    """One collection of chunk records. Use as a context manager, or call ``close()``."""

    def __init__(self, config: VectorStoreConfig, client: Client) -> None:
        self._config = config
        self._client = client
        self._collection: Collection | None = None
        self._info: IndexInfo | None = None

    @classmethod
    def open(
        cls, config: VectorStoreConfig, *, client_factory: ClientFactory = open_client
    ) -> ChromaRepository:
        with _chroma_errors(f"opening {config.persist_directory}"):
            client = client_factory(config.path)
        return cls(config, client)

    def close(self) -> None:
        """Releases the files (on some systems they stay locked until then)."""
        self._collection = None
        self._info = None
        with _chroma_errors("closing the client"):
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def config(self) -> VectorStoreConfig:
        return self._config

    # collection lifecycle

    def collection_names(self) -> list[str]:
        with _chroma_errors("listing collections"):
            return sorted(collection.name for collection in self._client.list_collections())

    def exists(self) -> bool:
        return self._config.collection_name in self.collection_names()

    def create(self, info: IndexInfo) -> None:
        with _chroma_errors(f"creating collection {self._config.collection_name}"):
            self._collection = self._client.create_collection(
                self._config.collection_name,
                configuration=cast(Any, {"hnsw": self._config.hnsw()}),
                metadata=info.to_chroma(),
                embedding_function=None,
            )
        self._info = info
        logger.info("created collection %s (%s distance)", self._config.collection_name, DISTANCE)

    def _get(self) -> Collection:
        if self._collection is None:
            if not self.exists():
                raise IndexNotReadyError(
                    f"collection {self._config.collection_name} does not exist in "
                    f"{self._config.persist_directory}; run python -m ingestion.pipeline"
                )
            with _chroma_errors(f"opening collection {self._config.collection_name}"):
                self._collection = self._client.get_collection(
                    self._config.collection_name, embedding_function=None
                )
        return self._collection

    def info(self) -> IndexInfo:
        if self._info is None:
            self._info = IndexInfo.from_chroma(self._get().metadata)
        return self._info

    def set_info(self, info: IndexInfo) -> None:
        with _chroma_errors("updating the collection metadata"):
            self._get().modify(metadata=info.to_chroma())  # replaces the whole metadata
        self._info = info

    def hnsw_problem(self) -> str | None:
        """Why the collection's HNSW settings differ from the configuration, or None."""
        with _chroma_errors("reading the collection configuration"):
            # The raw JSON: parsing ``configuration`` warns about the (absent) embedding
            # function, which Chroma records as "legacy".
            actual = dict(self._get().configuration_json.get("hnsw") or {})
        expected = self._config.hnsw()
        differing = sorted(key for key in expected if actual.get(key) != expected[key])
        if not differing:
            return None
        shown = ", ".join(
            f"{k}: index {actual.get(k)!r}, config {expected[k]!r}" for k in differing
        )
        return f"the collection's HNSW settings differ from the configuration ({shown})"

    def count(self) -> int:
        with _chroma_errors("counting records"):
            return self._get().count()

    # records

    def record_hashes(self) -> dict[str, str]:
        """chunk_id -> stored record_hash ("" if a record has none)."""
        collection = self._get()
        hashes: dict[str, str] = {}
        offset = 0
        while True:
            with _chroma_errors("reading records"):
                page = collection.get(
                    include=cast(Any, ["metadatas"]), limit=READ_PAGE, offset=offset
                )
            metadatas = page["metadatas"] or []
            for chunk_id, metadata in zip(page["ids"], metadatas, strict=True):
                value = (metadata or {}).get(RECORD_HASH_KEY)
                hashes[chunk_id] = value if isinstance(value, str) else ""
            if len(page["ids"]) < READ_PAGE:
                return hashes
            offset += READ_PAGE

    def upsert(self, records: Sequence[ChunkRecord]) -> None:
        """Adds new records and replaces existing ones with the same chunk_id."""
        ids = [record.chunk_id for record in records]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk_id in one upsert")
        dimension = self.info().dimension
        collection = self._get()
        size = self._config.write_batch_size
        for start in range(0, len(records), size):
            batch = records[start : start + size]
            matrix = _matrix(np.stack([r.embedding for r in batch]), dimension, "embeddings")
            metadatas = [
                {**r.metadata.to_chroma(), RECORD_HASH_KEY: r.record_hash()} for r in batch
            ]
            with _chroma_errors("writing records"):
                collection.upsert(
                    ids=[r.chunk_id for r in batch],
                    embeddings=matrix,
                    documents=[r.content for r in batch],
                    metadatas=cast(Any, metadatas),
                )

    def delete(self, chunk_ids: Sequence[str]) -> None:
        collection = self._get()
        size = self._config.write_batch_size
        for start in range(0, len(chunk_ids), size):
            with _chroma_errors("deleting records"):
                collection.delete(ids=list(chunk_ids[start : start + size]))

    # search

    def corpus(self) -> Corpus:
        """All records with text, metadata and vectors (491 chunks: about 1 MB in memory)."""
        collection = self._get()
        ids: list[str] = []
        contents: list[str] = []
        metadata: list[ChunkMetadata] = []
        vectors: list[Any] = []
        offset = 0
        while True:
            with _chroma_errors("reading records"):
                page = collection.get(
                    include=cast(Any, ["documents", "metadatas", "embeddings"]),
                    limit=READ_PAGE,
                    offset=offset,
                )
            ids.extend(page["ids"])
            contents.extend(d or "" for d in page["documents"] or [])
            metadata.extend(ChunkMetadata.from_chroma(m or {}) for m in page["metadatas"] or [])
            vectors.extend(page["embeddings"] if page["embeddings"] is not None else [])
            if len(page["ids"]) < READ_PAGE:
                break
            offset += READ_PAGE
        matrix = np.asarray(vectors, dtype=np.float32).reshape(len(ids), -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return Corpus(ids, contents, metadata, matrix / np.where(norms == 0, 1, norms))

    def search(
        self, vector: NDArray[Any], top_k: int, filters: SearchFilter | None = None
    ) -> list[SearchHit]:
        """The ``top_k`` records most similar to one query vector, most similar first."""
        return self.search_many(np.asarray(vector)[np.newaxis, :], top_k, filters)[0]

    def search_many(
        self, vectors: NDArray[Any], top_k: int, filters: SearchFilter | None = None
    ) -> list[list[SearchHit]]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be an integer from 1 to {MAX_TOP_K}")
        queries = _matrix(vectors, self.info().dimension, "query vectors")
        if not len(queries):
            return []
        where = filters.to_where() if filters else None
        with _chroma_errors("searching"):
            result = self._get().query(
                query_embeddings=queries,
                n_results=top_k,
                where=cast(Any, where),
                include=cast(Any, ["documents", "metadatas", "distances"]),
            )
        documents = result["documents"] or []
        metadatas = result["metadatas"] or []
        distances = result["distances"] or []
        hits: list[list[SearchHit]] = []
        for row, ids in enumerate(result["ids"]):
            row_hits: list[SearchHit] = []
            for rank, chunk_id in enumerate(ids, start=1):
                distance = float(distances[row][rank - 1])
                try:
                    metadata = ChunkMetadata.from_chroma(metadatas[row][rank - 1] or {})
                except ValueError as exc:
                    raise VectorStoreError(
                        f"invalid stored metadata for {chunk_id}: {exc}"
                    ) from exc
                row_hits.append(
                    SearchHit(
                        rank=rank,
                        chunk_id=chunk_id,
                        content=documents[row][rank - 1] or "",
                        metadata=metadata,
                        distance=distance,
                        similarity=float(np.clip(1.0 - distance, -1.0, 1.0)),
                    )
                )
            hits.append(row_hits)
        return hits

    def check_ready(self, embedding: EmbeddingConfig) -> IndexInfo:
        """For the backend: the index exists, matches ``embedding`` and is fully updated."""
        info = self.info()
        problem = info.problem(embedding)
        if problem:
            raise IndexNotReadyError(
                f"{problem}; rebuild with python -m ingestion.indexer --rebuild"
            )
        if info.sync_state != SYNC_COMPLETE:
            raise IndexNotReadyError(
                "the last index update did not complete; run python -m ingestion.indexer"
            )
        count = self.count()
        if count != info.record_count:
            raise IndexNotReadyError(
                f"the index holds {count} records, the last update wrote {info.record_count}; "
                "run python -m ingestion.indexer"
            )
        return info


def remove_store(config: VectorStoreConfig, *, client_factory: ClientFactory = open_client) -> bool:
    """Deletes the ChromaDB folder, for a rebuild. True if there was one.

    Refuses, with VectorStoreError, when the folder holds anything ChromaDB did not create,
    or collections other than ours: a wrong ``persist_directory`` must not delete data.
    Deleting the folder, rather than only the collection, also removes the index folders
    that ChromaDB 1.5.9 can leave behind when a collection is deleted.
    """
    directory = config.path
    if not directory.exists():
        return False
    if not directory.is_dir():
        raise VectorStoreError(f"refusing to delete {directory}: not a folder")
    foreign = sorted(
        entry.name
        for entry in directory.iterdir()
        if not (entry.is_file() and _STORE_FILE.fullmatch(entry.name))
        and not (entry.is_dir() and _STORE_DIR.fullmatch(entry.name))
    )
    if foreign:
        raise VectorStoreError(
            f"refusing to delete {directory}: it contains {', '.join(foreign[:5])}, "
            "which ChromaDB did not create"
        )
    if (directory / "chroma.sqlite3").exists():
        with ChromaRepository.open(config, client_factory=client_factory) as repository:
            others = [n for n in repository.collection_names() if n != config.collection_name]
        if others:
            raise VectorStoreError(
                f"refusing to delete {directory}: it also holds the collections {', '.join(others)}"
            )
    shutil.rmtree(directory)
    logger.info("deleted %s for a rebuild", directory)
    return True
