"""Shared test helpers (M6 onwards): chunk records in the chunker's schema, and unit vectors."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ingestion.chunker import CHUNK_SCHEMA_VERSION
from ingestion.file_utils import sha256_digest

ChunkFactory = Callable[..., dict[str, Any]]
VectorFactory = Callable[[str, int], NDArray[np.float32]]


def chunk_record(
    doc: str = "apis/page.html",
    section: str = "intro",
    index: int = 0,
    content: str = "Page > intro\n\nSome documentation text.",
    **changes: Any,
) -> dict[str, Any]:
    """One line of chunks.jsonl (chunk schema 1); content_hash and char_count follow content."""
    section_id = f"{doc}#{section}"
    record: dict[str, Any] = {
        "schema_version": CHUNK_SCHEMA_VERSION,
        "chunk_id": f"{section_id}::{index}",
        "doc_id": doc,
        "section_id": section_id,
        "source_url": f"https://docs.example.com/{doc}",
        "section_url": f"https://docs.example.com/{doc}#{section}",
        "page_title": "Page",
        "category": "common_kernel_apis",
        "category_label": "Common Kernel APIs",
        "section_heading": section,
        "parent_heading": None,
        "heading_path": [section],
        "breadcrumbs": ["APIs"],
        "chunk_index": index,
        "section_chunk_count": 1,
        "api_names": [],
        "block_types": ["paragraph"],
        "token_count": len(content.split()),
        "char_count": len(content),
        "flags": [],
        "content_hash": sha256_digest(content.encode("utf-8")),
        "content": content,
    }
    record.update(changes)
    return record


def unit_vector(text: str, dimension: int) -> NDArray[np.float32]:
    """A deterministic pseudo-random unit vector for ``text``."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    vector = np.random.default_rng(seed).normal(size=dimension)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


@pytest.fixture
def make_chunk() -> ChunkFactory:
    return chunk_record


@pytest.fixture
def make_vector() -> VectorFactory:
    return unit_vector
