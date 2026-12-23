"""Pipeline (M6): runs the step commands in order, stops at the first failure.

The integration test runs the real embed and index steps with their default paths in a
temporary working folder (real configuration files, a fake model, a real ChromaDB).
"""

from __future__ import annotations

import json
import re
import shutil
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from backend.app.repositories.chroma_repository import ChromaRepository, load_config
from backend.app.services.embedding_service import EmbeddingConfig, EmbeddingService
from ingestion import embedder, pipeline

REPO = Path(__file__).resolve().parents[2]


class Recorder:
    """Fake steps: record calls, return chosen exit codes."""

    def __init__(self, codes: dict[str, int] | None = None) -> None:
        self.codes = codes or {}
        self.calls: list[tuple[str, list[str]]] = []

    def runners(self) -> dict[str, pipeline.Runner]:
        def make(name: str) -> pipeline.Runner:
            def run(argv: Sequence[str]) -> int:
                self.calls.append((name, list(argv)))
                return self.codes.get(name, 0)

            return run

        return {name: make(name) for name in pipeline.STEPS}

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


def test_runs_every_step_in_order_with_the_log_level() -> None:
    recorder = Recorder()
    assert pipeline.main(["--log-level", "WARNING"], runners=recorder.runners()) == 0
    assert recorder.calls == [(name, ["--log-level", "WARNING"]) for name in pipeline.STEPS]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--start-at", "parse"], ["parse", "chunk", "embed", "index"]),
        (["--stop-after", "chunk"], ["crawl", "parse", "chunk"]),
        (["--start-at", "embed", "--stop-after", "embed"], ["embed"]),
    ],
)
def test_start_and_stop_select_a_range(argv: list[str], expected: list[str]) -> None:
    recorder = Recorder()
    assert pipeline.main(argv, runners=recorder.runners()) == 0
    assert recorder.names == expected


@pytest.mark.parametrize(("failing", "code"), [("crawl", 1), ("embed", 2)])
def test_stops_at_the_first_failing_step_and_returns_its_code(
    failing: str, code: int, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = Recorder({failing: code})
    assert pipeline.main([], runners=recorder.runners()) == code
    names = list(pipeline.STEPS)
    assert recorder.names == names[: names.index(failing) + 1]
    assert f"step {failing} failed (exit {code})" in caplog.text


# -- integration: embed -> index with the default paths --------------------------------------------


class FakeEncoder:
    """Hashed bag of words with the real model's dimension; no model is loaded."""

    def __init__(self, dimension: int, max_seq_length: int) -> None:
        self.dimension = dimension
        self.max_seq_length = max_seq_length

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(re.findall(r"\w+|[^\w\s]", text)) + 2 for text in texts]

    def encode(self, texts: Sequence[str], batch_size: int) -> NDArray[Any]:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
            vectors[row, 0] += 0.5
        return vectors


def test_embed_and_index_steps_work_together_with_default_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_chunk: Any
) -> None:
    for name in ("chunking.json", "embedding.json", "vector_store.json"):
        (tmp_path / "config").mkdir(exist_ok=True)
        shutil.copy(REPO / "config" / name, tmp_path / "config" / name)
    chunks = [
        make_chunk("apis/cb.html", "wait", 0, "Circular buffers > cb_wait_front\n\nWaits."),
        make_chunk("apis/cb.html", "push", 0, "Circular buffers > cb_push_back\n\nPushes."),
        make_chunk("guide/start.html", "intro", 0, "Getting Started\n\nKernels run on cores."),
    ]
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "chunks.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    loads: list[str] = []

    def service(config: EmbeddingConfig) -> EmbeddingService:
        loads.append(config.model_name)
        return EmbeddingService(config, FakeEncoder(config.dimension, config.max_seq_length))

    def embed(argv: Sequence[str]) -> int:
        return embedder.main(argv, service_factory=service)

    argv = ["--start-at", "embed", "--log-level", "WARNING"]
    assert pipeline.main(argv, runners={"embed": embed}) == 0
    store = load_config(Path("config/vector_store.json"))
    with ChromaRepository.open(store) as repository:
        assert repository.count() == len(chunks)
        assert repository.info().sync_state == "complete"
    report = json.loads(Path("data/processed/index_report.json").read_text(encoding="utf-8"))
    assert report["counts"]["added"] == 3

    assert pipeline.main(argv, runners={"embed": embed}) == 0  # unchanged inputs
    assert loads == ["BAAI/bge-small-en-v1.5"]  # the model was loaded once, by the first run
    report = json.loads(Path("data/processed/index_report.json").read_text(encoding="utf-8"))
    assert report["counts"]["unchanged"] == 3 and report["mode"] == "incremental"
    assert (tmp_path / "storage" / "chroma" / "chroma.sqlite3").exists()
