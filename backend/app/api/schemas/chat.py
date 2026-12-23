"""Request and response bodies of ``POST /chat`` (M8)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# The categories of config/page_selection.json. An unknown one is rejected with 422 instead of
# silently matching nothing.
Category = Literal[
    "getting_started_programming_model",
    "common_kernel_apis",
    "compute_apis",
    "data_movement_noc",
    "host_apis",
]


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        # Pre-filled in /docs "Try it out": a valid request (no filter = search everything).
        json_schema_extra={
            "examples": [{"question": "How do I wait for tiles in a circular buffer?"}]
        },
    )

    question: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    categories: list[Category] = Field(default_factory=list, max_length=10)


class CitationOut(BaseModel):
    label: str
    page_title: str
    section_heading: str
    url: str
    similarity: float


class ChunkOut(BaseModel):
    rank: int
    label: str | None
    chunk_id: str
    page_title: str
    section_heading: str
    url: str
    category: str
    similarity: float
    distance: float
    above_threshold: bool
    content: str


class UsageOut(BaseModel):
    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    cost_usd: float | None
    pricing_as_of: str


class ChatResponse(BaseModel):
    status: str  # answered, not_covered, not_found
    answer: str
    citations: list[CitationOut]
    chunks: list[ChunkOut]
    usage: UsageOut | None
    truncated: bool
    min_similarity: float
    timings_ms: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    index_records: int
    model: str
    embedding_model: str
    retrieval_mode: str = "dense"
    reranker: str = ""  # empty when reranking is off
