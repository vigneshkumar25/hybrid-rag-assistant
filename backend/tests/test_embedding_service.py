"""Tests for backend/app/services/embedding_service.py.

All tests but one use FakeEncoder, a deterministic stand-in for the model, so the suite
needs neither torch nor a model download. The real-model check is opt-in:

    RAG_TEST_REAL_MODEL=1 python -m pytest -m real_model
"""

from __future__ import annotations

import logging
import os
import re
import zlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from backend.app.services.embedding_service import (
    EmbeddingConfig,
    EmbeddingService,
    InputTooLongError,
    load_config,
)

REPO = Path(__file__).resolve().parents[2]
REPO_CONFIG = REPO / "config" / "embedding.json"


class FakeEncoder:
    """Hashed bag of words: deterministic, similar texts get similar vectors. Records calls."""

    def __init__(self, dimension: int = 8, max_seq_length: int = 512) -> None:
        self.dimension = dimension
        self.max_seq_length = max_seq_length
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int] = []

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(re.findall(r"\w+|[^\w\s]", text)) + 2 for text in texts]

    def encode(self, texts: Sequence[str], batch_size: int) -> NDArray[Any]:
        self.calls.append(list(texts))
        self.batch_sizes.append(batch_size)
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1.0
            vectors[row, 0] += 0.5  # never a zero vector
        return vectors * 3.0  # deliberately not unit length: the service normalizes


def config(**changes: Any) -> EmbeddingConfig:
    base = EmbeddingConfig(
        model_name="BAAI/bge-small-en-v1.5",
        model_revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        dimension=8,
        max_seq_length=512,
        query_instruction="Represent this sentence for searching relevant passages: ",
        passage_instruction="",
        batch_size=4,
        device="cpu",
    )
    return replace(base, **changes)


def service(**changes: Any) -> tuple[EmbeddingService, FakeEncoder]:
    cfg = config(**changes)
    encoder = FakeEncoder(dimension=cfg.dimension, max_seq_length=cfg.max_seq_length)
    return EmbeddingService(cfg, encoder), encoder


# --- configuration ---------------------------------------------------------------------


def test_repository_config_pins_bge_small() -> None:
    cfg = load_config(REPO_CONFIG)
    assert cfg.model_name == "BAAI/bge-small-en-v1.5"
    assert cfg.model_revision == "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    assert cfg.dimension == 384
    assert cfg.max_seq_length == 512
    assert cfg.query_instruction == "Represent this sentence for searching relevant passages: "
    assert cfg.passage_instruction == ""


@pytest.mark.parametrize(
    ("changes", "changed"),
    [
        ({"model_name": "BAAI/bge-base-en-v1.5"}, True),
        ({"model_revision": "0" * 40}, True),
        ({"dimension": 16}, True),
        ({"max_seq_length": 256}, True),
        ({"passage_instruction": "passage: "}, True),
        ({"batch_size": 64}, False),
        ({"device": "cuda"}, False),
        ({"query_instruction": ""}, False),
    ],
)
def test_passage_fingerprint_tracks_only_what_changes_passage_vectors(
    changes: dict[str, Any], changed: bool
) -> None:
    assert (config(**changes).passage_fingerprint() != config().passage_fingerprint()) is changed


def test_model_info_records_what_queries_must_match() -> None:
    info = config().model_info()
    assert info["model_name"] == "BAAI/bge-small-en-v1.5"
    assert info["model_revision"] == "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    assert info["dimension"] == 8
    assert info["normalized"] is True
    assert info["passage_fingerprint"] == config().passage_fingerprint()


# --- service ---------------------------------------------------------------------------


def test_load_uses_the_loader_and_logs_the_model(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[EmbeddingConfig] = []

    def loader(cfg: EmbeddingConfig) -> FakeEncoder:
        seen.append(cfg)
        return FakeEncoder()

    with caplog.at_level(logging.INFO):
        loaded = EmbeddingService.load(config(), loader=loader)
    assert seen == [config()]
    assert loaded.config == config()
    assert "BAAI/bge-small-en-v1.5@5c38ec7c405e" in caplog.text


def test_passages_become_unit_vectors_in_input_order() -> None:
    svc, _ = service()
    texts = ["circular buffer wait", "create a kernel", "dram buffer copy"]
    vectors = svc.embed_passages(texts)
    assert vectors.shape == (3, 8)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
    for row, text in enumerate(texts):
        np.testing.assert_allclose(vectors[row], svc.embed_passages([text])[0], rtol=1e-6)


def test_instructions_are_prepended_to_queries_and_passages() -> None:
    svc, encoder = service(query_instruction="query: ", passage_instruction="passage: ")
    svc.embed_passages(["a b", "c"])
    query = svc.embed_query("what is d?")
    assert encoder.calls == [["passage: a b", "passage: c"], ["query: what is d?"]]
    assert query.shape == (8,)


def test_query_vector_is_the_passage_vector_of_instruction_plus_question() -> None:
    svc, _ = service()
    question = "How do I wait for tiles?"
    np.testing.assert_allclose(
        svc.embed_query(question),
        svc.embed_passages([svc.config.query_instruction + question])[0],
        rtol=1e-6,
    )
    assert svc.embed_queries([question, question]).shape == (2, 8)


def test_no_texts_give_an_empty_matrix_without_calling_the_model() -> None:
    svc, encoder = service()
    assert svc.embed_passages([]).shape == (0, 8)
    assert encoder.calls == []


# --- real model loader (without the real library) ---------------------------------------


class _FakeTokenizer:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, list[list[int]]]:
        self.kwargs = kwargs
        return {"input_ids": [[0] * (len(text.split()) + 2) for text in texts]}


class _FakeSentenceTransformer:
    instances: list[_FakeSentenceTransformer] = []

    def __init__(self, name: str, **kwargs: Any) -> None:
        self.name = name
        self.kwargs = kwargs
        self.max_seq_length: int | None = 512
        self.tokenizer = _FakeTokenizer()
        self.encode_kwargs: dict[str, Any] = {}
        _FakeSentenceTransformer.instances.append(self)

    def get_embedding_dimension(self) -> int:
        return 8

    def encode(self, texts: list[str], **kwargs: Any) -> NDArray[Any]:
        self.encode_kwargs = kwargs
        return np.ones((len(texts), 8), dtype=np.float32)


# --- the one real-model check (opt-in) -------------------------------------------------


@pytest.mark.real_model
@pytest.mark.skipif(
    os.environ.get("RAG_TEST_REAL_MODEL") != "1",
    reason="set RAG_TEST_REAL_MODEL=1 to load the real model (downloads about 133 MB once)",
)
def test_real_model_end_to_end() -> None:
    cfg = load_config(REPO_CONFIG)
    svc = EmbeddingService.load(cfg)
    passages = [
        "cb_wait_front blocks until the requested number of tiles is available "
        "in the circular buffer.",
        "CreateKernel creates a data movement or compute kernel on the host and "
        "assigns it to a range of cores.",
        "Bananas are a good source of potassium.",
    ]
    vectors = svc.embed_passages(passages)
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    query = svc.embed_query("How do I wait for tiles in a circular buffer?")
    scores = vectors @ query
    assert int(np.argmax(scores)) == 0
    assert scores[0] > scores[2]
    np.testing.assert_allclose(
        query,
        svc.embed_passages(
            [cfg.query_instruction + "How do I wait for tiles in a circular buffer?"]
        )[0],
        atol=1e-5,
    )
    one_by_one = np.stack([svc.embed_passages([text])[0] for text in passages])
    np.testing.assert_allclose(one_by_one, vectors, atol=1e-5)
    with pytest.raises(InputTooLongError):
        svc.embed_passages(["word " * 600])
