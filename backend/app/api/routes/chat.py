"""``POST /chat`` and ``GET /health`` (M8)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.app.api.schemas.chat import ChatRequest, ChatResponse, HealthResponse
from backend.app.repositories.chroma_repository import SearchFilter
from backend.app.services.generation_service import GenerationError
from backend.app.services.rag_service import QuestionError

router = APIRouter()

# GenerationError kind -> (HTTP status, message shown to the client)
_GENERATION_STATUS = {
    "rate_limited": (429, "The answer service is busy (OpenAI rate limit). Try again shortly."),
    "timeout": (504, "The answer service timed out. Try again."),
    "unavailable": (503, "The answer service is unavailable. Try again shortly."),
}


def _runtime(request: Request) -> Any:
    return request.app.state.runtime


@router.post("/chat")
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    runtime = _runtime(request)
    filters = SearchFilter(categories=tuple(body.categories)) if body.categories else None
    try:
        result = runtime.service.answer(body.question, top_k=body.top_k, filters=filters)
    except QuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GenerationError as exc:
        status, message = _GENERATION_STATUS.get(
            exc.kind, (502, f"The answer could not be generated ({exc.kind}).")
        )
        raise HTTPException(status_code=status, detail=message) from exc
    return ChatResponse.model_validate(asdict(result))


@router.get("/health")
def health(request: Request) -> HealthResponse:
    runtime = _runtime(request)
    return HealthResponse(
        status="ok",
        index_records=runtime.repository.count(),
        model=runtime.model,
        embedding_model=runtime.embedding_model,
        retrieval_mode=getattr(runtime, "retrieval_mode", "dense"),
        reranker=getattr(runtime, "reranker", ""),
    )
