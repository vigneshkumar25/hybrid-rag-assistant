"""Keyword (sparse) retrieval with BM25 and reciprocal rank fusion (Phase 2).

Why both: dense vectors match meaning ("wait for data in a buffer" finds cb_wait_front's
tutorial), but they blur exact identifiers; BM25 matches the exact words and API names a
question uses (cb_reserve_back, noc_async_write_multicast) and rewards rare terms. The two
fail on different questions, so merging their rankings can raise recall.

Fusion uses ranks, not scores: cosine similarity (about 0.4-0.9) and BM25 (0 to 20+, depends
on the query) are on unrelated scales, and RRF needs no calibration between them. A chunk's
fused score is the sum of 1 / (k + rank) over the rankings that contain it; k (60 by default)
damps the advantage of the very first ranks, so a chunk ranked well by both retrievers beats
one ranked first by only one of them.

BM25 is rank_bm25's Okapi implementation (k1=1.5, b=0.75) over each chunk's page title,
heading path, API names and text. The index is built in memory from the ChromaDB records when
the backend starts (491 chunks: well under a second).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from backend.app.repositories.chroma_repository import Corpus, SearchFilter

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its of on or that the this "
    "to use used what when where which with you your into my me we our should there their "
    "if not no so than then these those was were will would".split()
)
_WORD = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def _parts(word: str) -> list[str]:
    return [p.lower() for chunk in word.split("_") for p in _CAMEL.findall(chunk)]


def tokenize(text: str, stopwords: frozenset[str] = STOPWORDS) -> list[str]:
    """Query processing for BM25: lowercase words without stopwords. An identifier counts as
    a whole and by its parts, so cb_wait_front also matches "wait", and CreateCircularBuffer
    also matches "circular buffer"."""
    tokens: list[str] = []
    for word in _WORD.findall(text):
        whole = word.lower()
        if whole in stopwords:
            continue
        tokens.append(whole)
        parts = [p for p in _parts(word) if p not in stopwords]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def api_name_words(corpus: Corpus) -> frozenset[str]:
    """Stopwords that are part of an API name in the corpus (where_tile, bitwise_and_tile ...):
    a question saying "where" or "and" may mean that API, so these are kept."""
    words = {p for meta in corpus.metadata for name in meta.api_names for p in _parts(name)}
    return STOPWORDS & frozenset(words)


def document_text(corpus: Corpus, i: int) -> str:
    meta = corpus.metadata[i]
    return " ".join([meta.page_title, *meta.heading_path, *meta.api_names, corpus.contents[i]])


class SparseIndex:
    def __init__(self, corpus: Corpus, stopwords: frozenset[str] = STOPWORDS) -> None:
        if not corpus.ids:
            raise ValueError("cannot build a keyword index over an empty corpus")
        self.corpus = corpus
        self.stopwords = stopwords
        docs = [tokenize(document_text(corpus, i), stopwords) for i in range(len(corpus.ids))]
        self._bm25 = BM25Okapi(docs)

    def search(self, question: str, top_k: int, filters: SearchFilter | None = None) -> list[int]:
        """Corpus rows of the ``top_k`` best BM25 matches (score > 0), best first."""
        terms = tokenize(question, self.stopwords)
        if not terms:
            return []
        scores = self._bm25.get_scores(terms)
        rows = [i for i in range(len(scores)) if scores[i] > 0 and self.corpus.matches(i, filters)]
        rows.sort(key=lambda i: (-scores[i], i))
        return rows[:top_k]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int) -> list[str]:
    """Items ordered by the sum of 1 / (k + rank) over the rankings (rank 1 = best)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    first_seen: dict[str, int] = {}  # ties: the earlier ranking, then the better rank
    for ranking in rankings:
        for item in ranking:
            first_seen.setdefault(item, len(first_seen))
    return sorted(fused, key=lambda item: (-fused[item], first_seen[item]))
