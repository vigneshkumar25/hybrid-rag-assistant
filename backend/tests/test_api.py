"""Backend API (M8) and the frontend's backend client (M9), with fake services."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.citation_service import Citation
from backend.app.services.rag_service import RagAnswer, RetrievedChunk, Usage
from frontend import streamlit_app

ANSWER = RagAnswer(
    status="answered",
    answer="Use cb_wait_front [S1].",
    citations=[Citation("S1", "a#b::0", "cb_wait_front", "cb_wait_front", "https://d/a#b", 0.8)],
    chunks=[
        RetrievedChunk(
            1,
            "S1",
            "a#b::0",
            "cb_wait_front",
            "cb_wait_front",
            "https://d/a#b",
            "common_kernel_apis",
            0.8,
            0.2,
            True,
            "text",
        )
    ],  # fmt: skip
    usage=Usage("gpt-6-luna", 2000, 0, 100, 0, 2100, 0.00025, "2026-12-10"),
    truncated=False,
    unknown_citation_labels=[],
    min_similarity=0.6,
    timings_ms={"total": 900.0},
)


class FakeService:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def answer(self, question: str, **options: Any) -> RagAnswer:
        self.calls.append({"question": question, **options})
        if self.error:
            raise self.error
        return ANSWER


def client(service: FakeService) -> TestClient:
    runtime = SimpleNamespace(
        service=service,
        repository=SimpleNamespace(count=lambda: 491),
        model="gpt-6-luna",
        embedding_model="BAAI/bge-small-en-v1.5@5c38ec7c405e",
        close=lambda: None,
    )
    return TestClient(create_app(runtime_factory=lambda: runtime), raise_server_exceptions=False)


def test_chat_returns_answer_citations_chunks_and_usage() -> None:
    service = FakeService()
    with client(service) as http:
        response = http.post(
            "/chat", json={"question": "How?", "top_k": 3, "categories": ["host_apis"]}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Use cb_wait_front [S1]." and body["status"] == "answered"
    assert body["citations"][0]["url"] == "https://d/a#b"
    assert body["usage"]["cost_usd"] == 0.00025
    assert service.calls[0]["top_k"] == 3
    assert service.calls[0]["filters"].categories == ("host_apis",)


@pytest.mark.parametrize(
    "body",
    [{"question": ""}, {"question": "x" * 1001}, {"question": "q", "top_k": 11},
     {"question": "q", "extra": 1}, {"question": "q", "categories": ["string"]}, {}],
)  # fmt: skip
def test_invalid_requests_are_rejected_with_422(body: dict[str, Any]) -> None:
    service = FakeService()
    with client(service) as http:
        assert http.post("/chat", json=body).status_code == 422
    assert service.calls == []


def test_root_redirects_to_the_chat_screen() -> None:
    with client(FakeService()) as http:
        response = http.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "http://localhost:8501"


def test_health_reports_the_index() -> None:
    with client(FakeService()) as http:
        body = http.get("/health").json()
    assert body == {"status": "ok", "index_records": 491, "model": "gpt-6-luna",
                    "embedding_model": "BAAI/bge-small-en-v1.5@5c38ec7c405e",
                    "retrieval_mode": "dense", "reranker": ""}  # fmt: skip


# -- frontend: backend client ---------------------------------------------------------------------


class FakeHttp:
    def __init__(
        self, response: httpx.Response | None = None, error: Exception | None = None
    ) -> None:
        self.response, self.error = response, error
        self.sent: dict[str, Any] = {}

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        self.sent = {"url": url, **kwargs}
        if self.error:
            raise self.error
        assert self.response is not None
        return self.response


def test_frontend_sends_the_question_and_returns_the_body() -> None:
    fake = FakeHttp(httpx.Response(200, json={"answer": "A"}))
    assert streamlit_app.ask("Q?", 4, ["host_apis"], client=fake) == {"answer": "A"}
    assert fake.sent["url"].endswith("/chat")
    assert fake.sent["json"] == {"question": "Q?", "top_k": 4, "categories": ["host_apis"]}


def test_frontend_turns_failures_into_messages() -> None:
    down = FakeHttp(error=httpx.ConnectError("refused"))
    assert "Cannot reach the backend" in streamlit_app.ask("Q", 5, [], client=down)["error"]
    busy = FakeHttp(httpx.Response(429, json={"detail": "busy"}))
    assert streamlit_app.ask("Q", 5, [], client=busy) == {"error": "busy (HTTP 429)"}
    invalid = FakeHttp(httpx.Response(422, json={"detail": [{"msg": "too long"}]}))
    assert streamlit_app.ask("Q", 5, [], client=invalid)["error"] == "too long (HTTP 422)"
