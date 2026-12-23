"""ChromaDB repository (M6): records, metadata round trip, search, filters, index identity.

Real ChromaDB in a temporary folder (embedded mode); Python-level network access is blocked.
"""

from __future__ import annotations

import shutil
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.app.repositories.chroma_repository import (
    DISTANCE,
    SYNC_COMPLETE,
    ChromaRepository,
    ChunkMetadata,
    ChunkRecord,
    IndexInfo,
    IndexNotReadyError,
    SearchFilter,
    VectorStoreConfig,
    load_config,
    remove_store,
)
from backend.app.services.embedding_service import EmbeddingConfig

REPO = Path(__file__).resolve().parents[2]
DIM = 8
EMBEDDING = EmbeddingConfig(
    model_name="BAAI/bge-small-en-v1.5",
    model_revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    dimension=DIM,
    max_seq_length=512,
    query_instruction="Represent this sentence for searching relevant passages: ",
    passage_instruction="",
    batch_size=32,
    device="cpu",
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    attempts: list[str] = []

    def refuse(self: socket.socket, address: Any) -> None:
        attempts.append(repr(address))
        raise OSError("network access blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    return attempts


def store_config(tmp_path: Path, **changes: Any) -> VectorStoreConfig:
    values: dict[str, Any] = {
        "persist_directory": str(tmp_path / "chroma"),
        "collection_name": "test_chunks",
        "hnsw_ef_construction": 100,
        "hnsw_ef_search": 100,
        "hnsw_max_neighbors": 16,
        "write_batch_size": 3,  # small, so that batching is exercised
    }
    values.update(changes)
    return VectorStoreConfig(**values)


def to_record(chunk: dict[str, Any], vector: np.ndarray) -> ChunkRecord:
    fields = {k: v for k, v in chunk.items() if k not in ("schema_version", "chunk_id", "content")}
    return ChunkRecord(
        chunk["chunk_id"], chunk["content"], ChunkMetadata.from_mapping(fields), vector
    )


@pytest.fixture
def records(make_chunk: Any, make_vector: Any) -> list[ChunkRecord]:
    chunks = [
        make_chunk("apis/cb.html", "cb-wait-front", 0, "cb_wait_front waits for tiles",
                   api_names=["cb_wait_front"], block_types=["api", "code"],
                   parent_heading="Circular buffers", category="common_kernel_apis"),
        make_chunk("apis/cb.html", "cb-push-back", 0, "cb_push_back publishes tiles",
                   api_names=["cb_push_back"], block_types=["api"], category="common_kernel_apis"),
        make_chunk("apis/noc.html", "noc-read", 0, "noc_async_read copies data",
                   api_names=["noc_async_read"], category="data_movement_noc"),
        make_chunk("apis/noc.html", "noc-read", 1, "noc_async_read_barrier waits",
                   api_names=["noc_async_read_barrier"], block_types=["code"],
                   category="data_movement_noc", flags=["split_code"]),
        make_chunk("guide/start.html", "intro", 0, "Getting started with kernels",
                   category="getting_started_programming_model"),
        make_chunk("guide/start.html", "tensix", 0, "Tensix cores run kernels",
                   category="getting_started_programming_model", breadcrumbs=[]),
        make_chunk("apis/host.html", "create-program", 0, "CreateProgram makes a program",
                   api_names=["CreateProgram"], category="host_apis"),
    ]  # fmt: skip
    return [to_record(chunk, make_vector(chunk["chunk_id"], DIM)) for chunk in chunks]


@pytest.fixture
def repository(tmp_path: Path) -> Iterator[ChromaRepository]:
    with ChromaRepository.open(store_config(tmp_path)) as repo:
        repo.create(IndexInfo.for_embedding(EMBEDDING))
        yield repo


def exact_ranking(records: list[ChunkRecord], query: np.ndarray) -> list[tuple[str, float]]:
    scores = [(r.chunk_id, float(np.dot(r.embedding, query))) for r in records]
    return sorted(scores, key=lambda item: -item[1])


# -- configuration ---------------------------------------------------------------------------


def test_repository_config_is_valid() -> None:
    config = load_config(REPO / "config" / "vector_store.json")
    assert config.collection_name == "tt_metalium_docs"
    assert Path(config.persist_directory) == Path("storage/chroma")
    assert config.hnsw() == {
        "space": "cosine",
        "ef_construction": 100,
        "ef_search": 100,
        "max_neighbors": 16,
    }


# -- records and metadata --------------------------------------------------------------------


def test_metadata_round_trip_restores_none_and_empty_lists(make_chunk: Any) -> None:
    chunk = make_chunk(api_names=[], flags=[], parent_heading=None)
    fields = {k: v for k, v in chunk.items() if k not in ("schema_version", "chunk_id", "content")}
    metadata = ChunkMetadata.from_mapping(fields)
    stored = metadata.to_chroma()
    assert "api_names" not in stored and "flags" not in stored and "parent_heading" not in stored
    assert stored["heading_path"] == ["intro"]  # non-empty lists stay lists (filterable)
    assert ChunkMetadata.from_chroma({**stored, "record_hash": "sha256:x"}) == metadata
    assert metadata.to_dict() == fields


def test_record_hash_follows_text_metadata_and_vector(
    records: list[ChunkRecord], make_chunk: Any
) -> None:
    base = records[0]
    same = ChunkRecord(base.chunk_id, base.content, base.metadata, base.embedding.copy())
    assert same.record_hash() == base.record_hash()
    retitled = ChunkMetadata.from_chroma({**base.metadata.to_chroma(), "page_title": "New"})
    assert ChunkRecord(base.chunk_id, base.content, retitled, base.embedding).record_hash() != (
        base.record_hash()
    )
    moved = base.embedding.copy()
    moved[0] += 1e-6
    assert ChunkRecord(base.chunk_id, base.content, base.metadata, moved).record_hash() != (
        base.record_hash()
    )


def test_search_filter_builds_chroma_where_clauses() -> None:
    assert SearchFilter().to_where() is None
    assert SearchFilter(categories=("host_apis",)).to_where() == {
        "category": {"$in": ["host_apis"]}
    }
    assert SearchFilter(api_names=("a", "b"), doc_ids=("d",)).to_where() == {
        "$and": [
            {"doc_id": {"$in": ["d"]}},
            {"$or": [{"api_names": {"$contains": "a"}}, {"api_names": {"$contains": "b"}}]},
        ]
    }
    with pytest.raises(ValueError, match="tuple"):
        SearchFilter(categories=["host_apis"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        SearchFilter(api_names=(" ",))
    with pytest.raises(ValueError, match="more than"):
        SearchFilter(doc_ids=tuple(f"d{i}" for i in range(51)))


# -- the repository on a real ChromaDB ---------------------------------------------------------


def test_collection_is_created_with_cosine_distance_and_index_info(
    repository: ChromaRepository,
) -> None:
    assert repository.exists()
    assert repository.hnsw_problem() is None
    info = repository.info()
    assert info.distance == DISTANCE == "cosine"
    assert info.passage_fingerprint == EMBEDDING.passage_fingerprint()
    assert info.sync_state == "in_progress" and info.record_count == 0


def test_upsert_stores_records_once_and_replaces_by_chunk_id(
    repository: ChromaRepository, records: list[ChunkRecord]
) -> None:
    repository.upsert(records)
    repository.upsert(records)  # same IDs again: replaced, not duplicated
    assert repository.count() == len(records)
    assert repository.record_hashes() == {r.chunk_id: r.record_hash() for r in records}

    first = records[0]
    retitled = ChunkMetadata.from_chroma({**first.metadata.to_chroma(), "page_title": "Renamed"})
    changed = ChunkRecord(first.chunk_id, first.content, retitled, first.embedding)
    repository.upsert([changed])
    assert repository.count() == len(records)
    assert repository.record_hashes()[first.chunk_id] == changed.record_hash()
    hit = repository.search(first.embedding, top_k=1)[0]
    assert hit.metadata.page_title == "Renamed"


def test_search_ranks_by_cosine_similarity_like_an_exact_computation(
    repository: ChromaRepository, records: list[ChunkRecord], make_vector: Any
) -> None:
    repository.upsert(records)
    for seed in range(20):
        query = make_vector(f"query {seed}", DIM)
        hits = repository.search(query, top_k=5)
        expected = exact_ranking(records, query)[:5]
        assert [h.chunk_id for h in hits] == [chunk_id for chunk_id, _ in expected]
        assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
        for hit, (_, similarity) in zip(hits, expected, strict=True):
            assert hit.similarity == pytest.approx(similarity, abs=1e-5)
            assert hit.distance == pytest.approx(1.0 - similarity, abs=1e-5)


def test_search_returns_text_and_complete_metadata(
    repository: ChromaRepository, records: list[ChunkRecord]
) -> None:
    repository.upsert(records)
    for record in records:
        hit = repository.search(record.embedding, top_k=1)[0]
        assert hit.chunk_id == record.chunk_id
        assert hit.content == record.content
        assert hit.metadata == record.metadata  # None and empty lists restored
        assert hit.similarity == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    ("search_filter", "expected"),
    [
        (SearchFilter(categories=("data_movement_noc",)), {"noc-read::0", "noc-read::1"}),
        (SearchFilter(categories=("host_apis", "data_movement_noc")),
         {"noc-read::0", "noc-read::1", "create-program::0"}),
        (SearchFilter(doc_ids=("guide/start.html",)), {"intro::0", "tensix::0"}),
        (SearchFilter(api_names=("cb_wait_front", "CreateProgram")),
         {"cb-wait-front::0", "create-program::0"}),
        (SearchFilter(block_types=("code",)), {"cb-wait-front::0", "noc-read::1"}),
        (SearchFilter(categories=("common_kernel_apis",), block_types=("code",)),
         {"cb-wait-front::0"}),
        (SearchFilter(api_names=("no_such_api",)), set()),
    ],
)  # fmt: skip
def test_metadata_filters_restrict_the_candidates(
    repository: ChromaRepository,
    records: list[ChunkRecord],
    search_filter: SearchFilter,
    expected: set[str],
) -> None:
    repository.upsert(records)
    hits = repository.search(records[0].embedding, top_k=10, filters=search_filter)
    assert {h.chunk_id.split("#")[1] for h in hits} == expected
    similarities = [h.similarity for h in hits]
    assert similarities == sorted(similarities, reverse=True)


def test_delete_removes_records_and_ignores_unknown_ids(
    repository: ChromaRepository, records: list[ChunkRecord]
) -> None:
    repository.upsert(records)
    gone = [records[0].chunk_id, records[3].chunk_id]
    repository.delete([*gone, "never/existed.html#x::0"])
    assert repository.count() == len(records) - 2
    assert set(repository.record_hashes()) == {r.chunk_id for r in records} - set(gone)
    assert gone[0] not in [h.chunk_id for h in repository.search(records[0].embedding, top_k=10)]


def test_index_persists_across_clients_and_close_releases_the_files(
    tmp_path: Path, records: list[ChunkRecord]
) -> None:
    config = store_config(tmp_path)
    with ChromaRepository.open(config) as repo:
        repo.create(IndexInfo.for_embedding(EMBEDDING))
        repo.upsert(records)
        repo.set_info(repo.info().with_state(SYNC_COMPLETE, record_count=7, digest="sha256:d"))
    with ChromaRepository.open(config) as repo:
        assert repo.count() == len(records)
        assert repo.info().sync_state == SYNC_COMPLETE
        assert repo.search(records[2].embedding, top_k=1)[0].chunk_id == records[2].chunk_id
    shutil.rmtree(config.path)  # fails on some systems if any file were still open


def test_check_ready_accepts_only_a_complete_matching_index(
    repository: ChromaRepository, records: list[ChunkRecord], tmp_path: Path
) -> None:
    repository.upsert(records)
    with pytest.raises(IndexNotReadyError, match="did not complete"):
        repository.check_ready(EMBEDDING)
    info = repository.info().with_state(SYNC_COMPLETE, record_count=len(records), digest="d")
    repository.set_info(info)
    assert repository.check_ready(EMBEDDING) == info

    other_model = EmbeddingConfig(**{**EMBEDDING.to_dict(), "passage_instruction": "passage: "})
    with pytest.raises(IndexNotReadyError, match="was built with .*--rebuild"):
        repository.check_ready(other_model)

    repository.delete([records[0].chunk_id])
    with pytest.raises(IndexNotReadyError, match="holds 6 records, the last update wrote 7"):
        repository.check_ready(EMBEDDING)

    with ChromaRepository.open(store_config(tmp_path / "empty")) as empty:
        assert not empty.exists()
        with pytest.raises(IndexNotReadyError, match="does not exist"):
            empty.check_ready(EMBEDDING)


# -- rebuild: deleting the store ---------------------------------------------------------------


def test_remove_store_deletes_only_a_chroma_folder_with_our_collection(
    tmp_path: Path, records: list[ChunkRecord]
) -> None:
    config = store_config(tmp_path)
    assert remove_store(config) is False  # nothing there
    with ChromaRepository.open(config) as repo:
        repo.create(IndexInfo.for_embedding(EMBEDDING))
        repo.upsert(records)
    assert remove_store(config) is True
    assert not config.path.exists()


# -- privacy and isolation ---------------------------------------------------------------------
