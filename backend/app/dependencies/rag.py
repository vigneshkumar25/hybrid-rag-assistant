"""Builds the RAG service from the configuration files and the server's environment.

Startup checks, before anything is served:
* the OpenAI key is set (its value is never logged);
* the index exists, matches the embedding configuration and is complete (``check_ready``);
* the embedding model loads (about 15-30 s on this laptop; once per process).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any

from backend.app.core.config import ConfigError, load_rag_config
from backend.app.repositories.chroma_repository import ChromaRepository
from backend.app.repositories.chroma_repository import load_config as load_store_config
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.embedding_service import load_config as load_embedding_config
from backend.app.services.generation_service import OpenAIGenerator, load_pricing
from backend.app.services.rag_service import RagService
from backend.app.services.rerank_service import CrossEncoderReranker
from backend.app.services.rerank_service import load_config as load_reranker_config
from backend.app.services.retrieval_service import RetrievalService
from backend.app.services.sparse_retrieval import SparseIndex

logger = logging.getLogger(__name__)


@dataclass
class RagRuntime:
    service: RagService
    repository: ChromaRepository
    index_records: int
    model: str
    embedding_model: str
    retrieval_mode: str = "dense"
    reranker: str = ""  # model@revision, empty when reranking is off

    def close(self) -> None:
        self.repository.close()


def build_runtime(settings: Any, **overrides: Any) -> RagRuntime:
    """``overrides`` replace config/rag.json values (evaluation, e.g. retrieval_mode)."""
    key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
    if not key.strip():
        raise ConfigError(
            "OPENAI_API_KEY is not set: put it in .env (see .env.example) or the environment"
        )
    rag_config = replace(load_rag_config(settings.rag_config), **overrides)
    embedding_config = load_embedding_config(settings.embedding_config)
    pricing = load_pricing(settings.pricing_config)
    repository = ChromaRepository.open(load_store_config(settings.vector_store_config))
    try:
        info = repository.check_ready(embedding_config)
        logger.info("index ready: %d records", info.record_count)
        embeddings = EmbeddingService.load(embedding_config)
        generator = OpenAIGenerator(rag_config, key)
        sparse = None
        if rag_config.retrieval_mode != "dense":
            sparse = SparseIndex(repository.corpus())
            logger.info("keyword index built: %d chunks", len(sparse.corpus.ids))
        reranker, reranker_name = None, ""
        if rag_config.rerank_candidates:
            reranker_config = load_reranker_config(settings.reranker_config)
            reranker = CrossEncoderReranker.load(reranker_config)
            reranker_name = f"{reranker_config.model_name}@{reranker_config.model_revision[:12]}"
            if rag_config.rerank_fusion_k:
                reranker_name += (
                    f" (blended with first-stage order, k={rag_config.rerank_fusion_k})"
                )
            logger.info(
                "reranker %s@%s loaded (%d candidates)",
                reranker_config.model_name,
                reranker_config.model_revision[:12],
                rag_config.rerank_candidates,
            )
    except BaseException:
        repository.close()
        raise
    service = RagService(
        RetrievalService(embeddings, repository, rag_config, sparse, reranker),
        generator,
        rag_config,
        pricing,
    )
    return RagRuntime(
        service=service,
        repository=repository,
        index_records=info.record_count,
        model=rag_config.model,
        embedding_model=f"{embedding_config.model_name}@{embedding_config.model_revision[:12]}",
        retrieval_mode=rag_config.retrieval_mode,
        reranker=reranker_name,
    )
