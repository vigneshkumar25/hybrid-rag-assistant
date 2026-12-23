"""Indexer (M6): chunks + vectors -> ChromaDB, incremental, verified, re-runs change nothing.

Real ChromaDB in a temporary folder; vectors are deterministic fakes (no model is loaded).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.app.repositories.chroma_repository import (
    SYNC_COMPLETE,
    ChromaRepository,
    IndexNotReadyError,
    VectorStoreConfig,
)
from backend.app.repositories.chroma_repository import load_config as load_store_config
from backend.app.services.embedding_service import EmbeddingConfig
from ingestion import embedder, indexer

REPO = Path(__file__).resolve().parents[2]
DIM = 8
MARKER_WORD = "zanzibarquokka"  # in every chunk's text; must never appear in logs


def embedding_config(**changes: Any) -> EmbeddingConfig:
    values: dict[str, Any] = {
        "model_name": "BAAI/bge-small-en-v1.5",
        "model_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "dimension": DIM,
        "max_seq_length": 512,
        "query_instruction": "Represent this sentence for searching relevant passages: ",
        "passage_instruction": "",
        "batch_size": 32,
        "device": "cpu",
    }
    values.update(changes)
    return EmbeddingConfig(**values)


@dataclass
class Workspace:
    """chunks.jsonl, embeddings.npz and both configs in a temporary folder."""

    root: Path
    make_chunk: Any
    make_vector: Any

    def __post_init__(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunks_path = self.root / "chunks.jsonl"
        self.embeddings_path = self.root / "embeddings.npz"
        self.embedding_config_path = self.root / "embedding.json"
        self.store_config_path = self.root / "vector_store.json"
        self.report_path = self.root / "index_report.json"
        self.embedding = embedding_config()
        self.write_store_config()

    def write_store_config(self, **changes: Any) -> None:
        data = json.loads((REPO / "config" / "vector_store.json").read_text(encoding="utf-8"))
        data.update(persist_directory=str(self.root / "chroma"), write_batch_size=4, **changes)
        self.store_config_path.write_text(json.dumps(data), encoding="utf-8")

    @property
    def store(self) -> VectorStoreConfig:
        return load_store_config(self.store_config_path)

    def chunk(self, section: str, text: str, **changes: Any) -> dict[str, Any]:
        doc = changes.pop("doc", "apis/page.html")
        content = f"Page > {section}\n\n{text} {MARKER_WORD}"
        return dict(self.make_chunk(doc, section, 0, content, **changes))

    def write(self, chunks: list[dict[str, Any]], *, config: EmbeddingConfig | None = None) -> None:
        """Writes the chunks and an embedding store holding a vector for each."""
        self.embedding = config or self.embedding
        self.embedding_config_path.write_text(
            json.dumps(self.embedding.to_dict()), encoding="utf-8"
        )
        self.chunks_path.write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
        vectors = {c["content_hash"]: self.make_vector(c["content"], DIM) for c in chunks}
        self.embeddings_path.write_bytes(embedder.store_bytes(vectors, self.embedding))

    def run(self, *extra: str) -> int:
        return indexer.main(
            [
                "--chunks", str(self.chunks_path),
                "--embeddings", str(self.embeddings_path),
                "--embedding-config", str(self.embedding_config_path),
                "--config", str(self.store_config_path),
                "--report", str(self.report_path),
                "--log-level", "DEBUG",
                *extra,
            ]
        )  # fmt: skip

    def report(self) -> dict[str, Any]:
        return dict(json.loads(self.report_path.read_text(encoding="utf-8")))

    def stored(self) -> dict[str, str]:
        with ChromaRepository.open(self.store) as repository:
            return repository.record_hashes()


@pytest.fixture
def ws(tmp_path: Path, make_chunk: Any, make_vector: Any) -> Workspace:
    return Workspace(tmp_path, make_chunk, make_vector)


def base_chunks(ws: Workspace) -> list[dict[str, Any]]:
    return [
        ws.chunk("cb-wait-front", "cb_wait_front waits for tiles", api_names=["cb_wait_front"]),
        ws.chunk("cb-push-back", "cb_push_back publishes tiles", api_names=["cb_push_back"]),
        ws.chunk("noc-read", "noc_async_read copies data", doc="apis/noc.html"),
        ws.chunk("intro", "Getting started", doc="guide/start.html", breadcrumbs=[]),
        ws.chunk("tensix", "Tensix cores", doc="guide/start.html", parent_heading="Intro"),
        ws.chunk("program", "CreateProgram", doc="apis/host.html", category="host_apis"),
    ]


class WriteSpy:
    """Counts the repository's write calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[str] = []
        for name in ("create", "upsert", "delete", "set_info"):
            original = getattr(ChromaRepository, name)

            def spy(self_: Any, *args: Any, _name: str = name, _f: Any = original) -> Any:
                if _name not in ("upsert", "delete") or args[0]:  # empty lists write nothing
                    self.calls.append(_name)
                return _f(self_, *args)

            monkeypatch.setattr(ChromaRepository, name, spy)


# -- the normal cycle --------------------------------------------------------------------------


def test_first_run_builds_a_complete_verified_index(ws: Workspace) -> None:
    chunks = base_chunks(ws)
    ws.write(chunks)
    assert ws.run() == 0

    report = ws.report()
    assert report["mode"] == "created"
    assert report["counts"] == {
        "chunks": 6, "added": 6, "updated": 0, "deleted": 0, "unchanged": 0, "records": 6,
    }  # fmt: skip
    assert report["verification"] == {
        "passed": True,
        "record_count_matches": True,
        "record_hashes_match": True,
        "self_retrieval": {"found_first": 6, "of": 6},
        "problems": [],
    }
    assert report["store"]["distance"] == "cosine"
    assert report["embedding"]["passage_fingerprint"] == ws.embedding.passage_fingerprint()
    with ChromaRepository.open(ws.store) as repository:
        info = repository.check_ready(ws.embedding)
        assert repository.count() == len(chunks)  # record count matches chunk count
    assert info.sync_state == SYNC_COMPLETE
    assert info.record_count == 6
    assert info.collection_digest == report["collection_digest"]


def test_second_run_with_the_same_inputs_writes_nothing(
    ws: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws.write(base_chunks(ws))
    assert ws.run() == 0
    first = ws.report()

    spy = WriteSpy(monkeypatch)
    assert ws.run() == 0
    second = ws.report()
    assert spy.calls == []
    assert second["mode"] == "incremental"
    assert second["counts"]["unchanged"] == 6
    assert second["counts"]["added"] + second["counts"]["updated"] == 0
    assert second["counts"]["deleted"] == 0
    assert second["collection_digest"] == first["collection_digest"]
    assert second["verification"]["passed"] is True


def test_changes_are_applied_incrementally_and_stale_records_deleted(
    ws: Workspace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chunks = base_chunks(ws)
    ws.write(chunks)
    assert ws.run() == 0

    edited = ws.chunk("cb-push-back", "cb_push_back publishes tiles to the consumer",
                      api_names=["cb_push_back"])  # fmt: skip
    retitled = {**chunks[2], "page_title": "NoC APIs"}  # metadata only: same text and vector
    added = ws.chunk("new-api", "noc_async_write copies data out", doc="apis/noc.html")
    new_chunks = [chunks[0], edited, retitled, chunks[4], chunks[5], added]  # chunks[3] gone
    ws.write(new_chunks)
    spy = WriteSpy(monkeypatch)
    assert ws.run() == 0

    counts = ws.report()["counts"]
    assert counts == {
        "chunks": 6, "added": 1, "updated": 2, "deleted": 1, "unchanged": 3, "records": 6,
    }  # fmt: skip
    assert ws.report()["examples"]["deleted"] == [chunks[3]["chunk_id"]]
    assert spy.calls == ["set_info", "upsert", "delete", "set_info"]
    assert set(ws.stored()) == {c["chunk_id"] for c in new_chunks}
    with ChromaRepository.open(ws.store) as repository:
        hit = repository.search(ws.make_vector(retitled["content"], DIM), top_k=1)[0]
        assert hit.metadata.page_title == "NoC APIs"
        assert repository.check_ready(ws.embedding).record_count == 6

    # The incrementally updated index equals one built from scratch with the same inputs.
    fresh = Workspace(tmp_path / "fresh", ws.make_chunk, ws.make_vector)
    fresh.write(new_chunks)
    assert fresh.run() == 0
    assert fresh.report()["collection_digest"] == ws.report()["collection_digest"]
    assert fresh.stored() == ws.stored()


# -- index identity and rebuild ----------------------------------------------------------------


def test_changed_model_settings_require_rebuild(
    ws: Workspace, caplog: pytest.LogCaptureFixture
) -> None:
    chunks = base_chunks(ws)
    ws.write(chunks)
    assert ws.run() == 0

    ws.write(chunks, config=embedding_config(passage_instruction="passage: "))
    assert ws.run() == 2
    assert "was built with" in caplog.text and "--rebuild" in caplog.text
    with ChromaRepository.open(ws.store) as repository, pytest.raises(IndexNotReadyError):
        repository.check_ready(ws.embedding)

    assert ws.run("--rebuild") == 0
    assert ws.report()["mode"] == "rebuilt"
    assert ws.report()["counts"]["added"] == 6
    with ChromaRepository.open(ws.store) as repository:
        repository.check_ready(ws.embedding)
    leftovers = [p.name for p in (ws.root / "chroma").iterdir() if p.is_dir()]
    assert len(leftovers) == 1  # the old index folder was removed with the store


def test_rebuild_of_a_missing_index_creates_it(ws: Workspace) -> None:
    ws.write(base_chunks(ws))
    assert ws.run("--rebuild") == 0
    assert ws.report()["mode"] == "created"


# -- failures leave the index marked incomplete --------------------------------------------------


# -- invalid input -------------------------------------------------------------------------------


# -- consistency with the rest of the pipeline ---------------------------------------------------


def test_real_chunks_are_accepted_when_present() -> None:
    """The real chunker output and vectors join completely (skipped on a fresh checkout)."""
    chunks = REPO / "data" / "processed" / "chunks.jsonl"
    store = REPO / "data" / "processed" / "embeddings.npz"
    if not chunks.exists() or not store.exists():
        pytest.skip("no generated data; run the pipeline first")
    config = EmbeddingConfig.from_dict(
        json.loads((REPO / "config" / "embedding.json").read_text(encoding="utf-8"))
    )
    vectors, status = embedder.read_store(store, config)
    if status != "used":
        pytest.skip(f"embedding store is {status}")
    records = indexer.load_records(chunks, vectors)
    lines = [line for line in chunks.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == len(lines)
    assert all(np.isclose(np.linalg.norm(r.embedding), 1.0, atol=1e-3) for r in records)
