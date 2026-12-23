"""Retrieval: question -> top-k chunks -> similarity threshold (M7; modes added in Phase 2).

``retrieval_mode`` in config/rag.json chooses the ranking:
* dense:  query vector -> ChromaDB nearest neighbours (Phase 1);
* bm25:   keyword search only (sparse_retrieval.SparseIndex);
* hybrid: the top ``candidate_k`` of both, merged with reciprocal rank fusion (``rrf_k``).

With ``rerank_candidates`` > 0 and a reranker, that many first-stage chunks are re-scored by a
cross-encoder (rerank_service) and the best ``top_k`` are kept; with ``rerank_fusion_k`` > 0 the
reranker's order is blended with the first-stage order by reciprocal rank fusion.

Whatever the mode, every hit carries the cosine similarity of its vector to the question, and
chunks below ``min_similarity`` are reported but never sent to the LLM; with none left the
answer is "not found" without an OpenAI call. The question is embedded with the same service
that embedded the chunks (D-021), so both sides use the same model, revision and formatting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from backend.app.core.config import RagConfig
from backend.app.repositories.chroma_repository import SearchFilter, SearchHit
from backend.app.services.rerank_service import Reranker, rerank_order
from backend.app.services.sparse_retrieval import SparseIndex, reciprocal_rank_fusion


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> NDArray[Any]: ...


class VectorSearch(Protocol):
    def search(
        self, vector: NDArray[Any], top_k: int, filters: SearchFilter | None = None
    ) -> list[SearchHit]: ...


@dataclass(frozen=True)
class Retrieval:
    hits: list[SearchHit]  # the top_k most similar chunks, most similar first
    relevant: list[SearchHit]  # those at or above min_similarity, same order
    top_k: int
    min_similarity: float
    embed_ms: float
    search_ms: float  # first-stage ranking: dense, keyword and fusion
    mode: str = "dense"
    rerank_ms: float = 0.0  # 0 when reranking is off


class RetrievalService:
    def __init__(
        self,
        embedder: QueryEmbedder,
        search: VectorSearch,
        config: RagConfig,
        sparse: SparseIndex | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        if config.retrieval_mode != "dense" and sparse is None:
            raise ValueError(f"retrieval_mode {config.retrieval_mode} needs a keyword index")
        self._embedder = embedder
        self._search = search
        self._config = config
        self._sparse = sparse
        self._reranker = reranker if config.rerank_candidates else None
        self._rows = {cid: i for i, cid in enumerate(sparse.corpus.ids)} if sparse else {}

    def retrieve(
        self, question: str, *, top_k: int | None = None, filters: SearchFilter | None = None
    ) -> Retrieval:
        k = self._config.top_k if top_k is None else top_k
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= self._config.max_top_k:
            raise ValueError(f"top_k must be an integer from 1 to {self._config.max_top_k}")
        started = time.perf_counter()
        vector = self._embedder.embed_query(question)
        embedded = time.perf_counter()
        pool = self._config.rerank_candidates if self._reranker else 0
        hits = self._rank(question, vector, max(k, pool), filters)
        searched = time.perf_counter()
        rerank_ms = 0.0
        if self._reranker is not None:
            texts = [f"{hit.metadata.page_title}\n{hit.content}" for hit in hits]
            order, rerank_ms = rerank_order(self._reranker, question, texts)
            if self._config.rerank_fusion_k:
                ids = [hit.chunk_id for hit in hits]
                fused = reciprocal_rank_fusion(
                    [ids, [ids[i] for i in order]], self._config.rerank_fusion_k
                )
                position = {chunk_id: i for i, chunk_id in enumerate(ids)}
                order = [position[chunk_id] for chunk_id in fused]
            hits = [replace(hits[i], rank=rank) for rank, i in enumerate(order, start=1)]
        hits = hits[:k]
        threshold = self._config.min_similarity
        return Retrieval(
            hits=hits,
            relevant=[hit for hit in hits if hit.similarity >= threshold],
            top_k=k,
            min_similarity=threshold,
            embed_ms=(embedded - started) * 1000,
            search_ms=(searched - embedded) * 1000,
            mode=self._config.retrieval_mode,
            rerank_ms=rerank_ms,
        )

    def _rank(
        self, question: str, vector: NDArray[Any], k: int, filters: SearchFilter | None
    ) -> list[SearchHit]:
        mode = self._config.retrieval_mode
        if mode == "dense" or self._sparse is None:
            return self._search.search(vector, k, filters)
        depth = max(k, self._config.candidate_k)
        corpus = self._sparse.corpus
        keyword = [corpus.ids[i] for i in self._sparse.search(question, depth, filters)]
        if mode == "bm25":
            ranked = keyword
        else:
            dense = [hit.chunk_id for hit in self._search.search(vector, depth, filters)]
            ranked = reciprocal_rank_fusion([dense, keyword], self._config.rrf_k)
            if self._reranker is not None and self._config.rerank_pool == "union":
                half = max(1, k // 2)  # k = the reranker's candidate count here
                pick = set(dense[:half]) | set(keyword[:half])
                ranked = [chunk_id for chunk_id in ranked if chunk_id in pick]
        query = np.asarray(vector, dtype=np.float32)
        hits = []
        for rank, chunk_id in enumerate(ranked[:k], start=1):
            row = self._rows[chunk_id]
            similarity = float(np.clip(corpus.vectors[row] @ query, -1.0, 1.0))
            hits.append(
                SearchHit(
                    rank=rank,
                    chunk_id=chunk_id,
                    content=corpus.contents[row],
                    metadata=corpus.metadata[row],
                    distance=1.0 - similarity,
                    similarity=similarity,
                )
            )
        return hits
