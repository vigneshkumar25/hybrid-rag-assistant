"""Tests for ingestion/embedder.py (fake model; no torch, no download)."""

from __future__ import annotations

import json
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from backend.app.services.embedding_service import (
    EmbeddingConfig,
    EmbeddingService,
    load_config,
)
from ingestion import embedder
from ingestion.chunker import CHUNK_SCHEMA_VERSION
from ingestion.chunker import load_config as load_chunking_config
from ingestion.file_utils import sha256_digest

REPO = Path(__file__).resolve().parents[2]
MARKER_WORD = "zanzibarquokka"  # appears in chunk text; must never appear in logs


class FakeEncoder:
    """Hashed bag of words (same idea as in test_embedding_service.py). Records calls."""

    def __init__(self, dimension: int = 8, max_seq_length: int = 512) -> None:
        self.dimension = dimension
        self.max_seq_length = max_seq_length
        self.calls: list[list[str]] = []

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(re.findall(r"\w+|[^\w\s]", text)) + 2 for text in texts]

    def encode(self, texts: Sequence[str], batch_size: int) -> NDArray[Any]:
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
            vectors[row, 0] += 0.5
        return vectors

    @property
    def embedded(self) -> list[str]:
        return [text for call in self.calls for text in call]


class Factory:
    """service_factory for embedder.main: counts model loads."""

    def __init__(self, encoder: FakeEncoder | None = None) -> None:
        self.encoder = encoder or FakeEncoder()
        self.loads = 0

    def __call__(self, config: EmbeddingConfig) -> EmbeddingService:
        self.loads += 1
        return EmbeddingService(config, self.encoder)


@dataclass
class Workspace:
    root: Path

    @property
    def chunks(self) -> Path:
        return self.root / "chunks.jsonl"

    @property
    def config(self) -> Path:
        return self.root / "embedding.json"

    @property
    def chunking_config(self) -> Path:
        return self.root / "chunking.json"

    @property
    def out(self) -> Path:
        return self.root / "out" / "embeddings.npz"

    @property
    def report_path(self) -> Path:
        return self.root / "out" / "embedding_report.json"

    def report(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.report_path.read_text(encoding="utf-8"))
        return data

    def write_config(self, **changes: Any) -> None:
        data = {**json.loads((REPO / "config" / "embedding.json").read_text("utf-8")), **changes}
        self.config.write_text(json.dumps(data), encoding="utf-8")

    def write_chunks(self, contents: dict[str, str]) -> None:
        self.chunks.write_text(
            "".join(json.dumps(record(i, c)) + "\n" for i, c in contents.items()),
            encoding="utf-8",
        )

    def store(self) -> dict[str, NDArray[Any]]:
        with np.load(self.out, allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    def run(self, *extra: str, factory: Factory | None = None) -> int:
        return embedder.main(
            [
                "--chunks",
                str(self.chunks),
                "--config",
                str(self.config),
                "--chunking-config",
                str(self.chunking_config),
                "--out",
                str(self.out),
                "--report",
                str(self.report_path),
                *extra,
            ],
            service_factory=factory or Factory(),
        )


def record(chunk_id: str, content: str, **changes: Any) -> dict[str, Any]:
    return {
        "schema_version": CHUNK_SCHEMA_VERSION,
        "chunk_id": chunk_id,
        "content_hash": sha256_digest(content.encode("utf-8")),
        "token_count": len(content.split()),
        "content": content,
        **changes,
    }


def digest(content: str) -> str:
    return sha256_digest(content.encode("utf-8"))


CONTENTS = {
    "a.html#x::0": "Page A > X\n\ncb_wait_front waits for tiles",
    "a.html#x::1": f"Page A > X\n\nthe {MARKER_WORD} section explains buffers",
    "b.html#y::0": "Page B > Y\n\nCreateKernel creates a kernel",
    "b.html#z::0": "Page A > X\n\ncb_wait_front waits for tiles",  # same text as the first
}


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    workspace = Workspace(tmp_path)
    workspace.write_config(dimension=8)
    workspace.chunking_config.write_text(
        (REPO / "config" / "chunking.json").read_text("utf-8"), encoding="utf-8"
    )
    workspace.write_chunks(CONTENTS)
    return workspace


# --- incremental embedding -------------------------------------------------------------


def test_first_run_embeds_each_distinct_text_once(ws: Workspace) -> None:
    factory = Factory()
    assert ws.run(factory=factory) == 0
    assert factory.loads == 1
    assert sorted(factory.encoder.embedded) == sorted(set(CONTENTS.values()))

    store = ws.store()
    assert store["content_hashes"].tolist() == sorted({digest(c) for c in CONTENTS.values()})
    assert store["vectors"].shape == (3, 8)
    assert store["vectors"].dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(store["vectors"], axis=1), 1.0, rtol=1e-6)
    fresh = EmbeddingService(load_config(ws.config), FakeEncoder())
    for content_hash, vector in zip(store["content_hashes"], store["vectors"], strict=True):
        content = next(c for c in CONTENTS.values() if digest(c) == content_hash)
        np.testing.assert_allclose(vector, fresh.embed_passages([content])[0], rtol=1e-6)

    report = ws.report()
    assert report["counts"] == {"chunks": 4, "unique_texts": 3, "vectors": 3}
    assert report["cache"] == {"status": "missing", "reused": 0, "computed": 3, "dropped": 0}
    assert report["timing"]["model_loaded"] is True


def test_second_run_reuses_every_vector_without_loading_the_model(ws: Workspace) -> None:
    assert ws.run() == 0
    before = ws.store()
    factory = Factory()
    assert ws.run(factory=factory) == 0
    assert factory.loads == 0
    after = ws.store()
    assert after["content_hashes"].tolist() == before["content_hashes"].tolist()
    np.testing.assert_array_equal(after["vectors"], before["vectors"])
    report = ws.report()
    assert report["cache"] == {"status": "used", "reused": 3, "computed": 0, "dropped": 0}
    assert report["timing"] == {
        "model_loaded": False,
        "load_seconds": None,
        "embed_seconds": None,
        "texts_per_second": None,
    }


def test_only_new_or_changed_texts_are_embedded(ws: Workspace) -> None:
    assert ws.run() == 0
    contents = dict(CONTENTS)
    contents["b.html#y::0"] = "Page B > Y\n\nCreateKernel creates a compute kernel"  # changed
    del contents["a.html#x::1"]  # removed
    contents["c.html#w::0"] = "Page C > W\n\nnew section"  # added
    ws.write_chunks(contents)
    factory = Factory()
    assert ws.run(factory=factory) == 0
    assert factory.encoder.embedded == [contents["b.html#y::0"], contents["c.html#w::0"]]
    assert ws.report()["cache"] == {"status": "used", "reused": 1, "computed": 2, "dropped": 2}
    assert ws.store()["content_hashes"].tolist() == sorted({digest(c) for c in contents.values()})


def test_changed_passage_settings_recompute_everything(ws: Workspace) -> None:
    assert ws.run() == 0
    ws.write_config(dimension=8, passage_instruction="passage: ")
    factory = Factory()
    assert ws.run(factory=factory) == 0
    assert sorted(factory.encoder.embedded) == sorted(
        "passage: " + c for c in set(CONTENTS.values())
    )
    assert ws.report()["cache"]["status"] == "model settings changed"


def test_settings_that_do_not_change_vectors_keep_the_cache(ws: Workspace) -> None:
    assert ws.run() == 0
    ws.write_config(dimension=8, batch_size=7, query_instruction="")
    factory = Factory()
    assert ws.run(factory=factory) == 0
    assert factory.loads == 0


def test_rebuild_ignores_the_cache(ws: Workspace) -> None:
    assert ws.run() == 0
    factory = Factory()
    assert ws.run("--rebuild", factory=factory) == 0
    assert len(factory.encoder.embedded) == 3
    assert ws.report()["cache"]["status"] == "rebuild requested"


# --- the stored vectors ----------------------------------------------------------------


# --- errors ----------------------------------------------------------------------------


# --- report and repository configuration --------------------------------------------------


def test_repository_configs_name_the_same_model() -> None:
    embedder.check_models_agree(
        load_chunking_config(REPO / "config" / "chunking.json"),
        load_config(REPO / "config" / "embedding.json"),
    )
