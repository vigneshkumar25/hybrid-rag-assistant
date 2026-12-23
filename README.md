# hybrid-rag-assistant

A hybrid RAG chatbot that answers questions from technical documentation with cited sources, and says so when the docs don't cover a question. Built and evaluated on Tenstorrent's TT-Metalium documentation (218 pages).

*Unofficial project; not affiliated with Tenstorrent.*

<!-- Demo: record about 20 s (ask a question, show the answer and its sources), save it as
     docs/demo.gif, then replace this comment with:  ![Demo](docs/demo.gif)  -->

**Stack:** FastAPI, Streamlit, ChromaDB, BM25, local `bge-small` embeddings, MiniLM cross-encoder reranker, OpenAI.

```
question ─► dense + BM25 search ─► rank fusion ─► rerank ─► top 5 excerpts ─► LLM answer with citations
                                                    └─► nothing relevant? "not found", no LLM call
```

## Results

62 hand-written questions (57 answerable, 5 off-topic) over 218 indexed pages, compared with the same LLM without retrieval:

| | No retrieval | This chatbot |
|---|---|---|
| Correct / partly / incorrect | 7 / 38 / 12 | **32 / 21 / 4** |
| Claims supported by the docs | 39% | **98%** |
| Off-topic questions refused | 3 of 5 | **5 of 5** |

Right page in the top 5 search results: 91%. Median answer time: 2.1 s.

Details and caveats: [docs/results.md](docs/results.md).

## Run it (Python 3.14)

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # then add OPENAI_API_KEY
python -m ingestion.pipeline                           # crawl and index the docs
python -m uvicorn backend.app.main:app --port 8000
python -m streamlit run frontend/streamlit_app.py      # http://localhost:8501
```

Tests: `python -m pytest -q`. Configuration and security notes: [docs/operations.md](docs/operations.md).
