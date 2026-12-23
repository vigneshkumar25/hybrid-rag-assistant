"""FastAPI backend (M8, minimal for a personal project).

Run from the repository root (local machine only):

    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

At startup it checks the OpenAI key, the index and the embedding model, and refuses to start
if any is missing. The key stays in this process: it is never returned, logged or sent to
the frontend. Errors reach the client as short messages, never stack traces.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse

from backend.app.api.routes.chat import router
from backend.app.core.config import load_settings
from backend.app.dependencies.rag import build_runtime

logger = logging.getLogger("backend")


def create_app(runtime_factory: Callable[[], Any] | None = None) -> FastAPI:
    """``runtime_factory`` replaces the real services in tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        factory = runtime_factory or (lambda: build_runtime(load_settings()))
        app.state.runtime = factory()
        logger.info("backend ready")
        try:
            yield
        finally:
            close = getattr(app.state.runtime, "close", None)
            if callable(close):
                close()

    app = FastAPI(title="TT-Metalium documentation assistant", version="0.1.0", lifespan=lifespan)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        # The backend has no page of its own: a browser opening it is sent to the chat screen.
        return RedirectResponse(os.environ.get("CHAT_UI_URL", "http://localhost:8501"))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled %s on %s", type(exc).__name__, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal error."})

    return app


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for name in ("httpx", "httpx2", "httpcore", "httpcore2", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)


_configure_logging()
app = create_app()
