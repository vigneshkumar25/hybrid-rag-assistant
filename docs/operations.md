# How it works, configuration and security

Reference material moved out of the README: the components, the request path, the settings, the secrets handling, and what a real deployment would still need.

## Components

| Component | Code | Responsibility |
|---|---|---|
| Streamlit frontend | `frontend/streamlit_app.py` | Chat UI. Sends questions to the backend over HTTP; shows answers, sources and optional debug details. Holds no secret; never calls OpenAI or ChromaDB |
| FastAPI backend | `backend/app/main.py`, `backend/app/api/` | `POST /chat` and `GET /health`; request validation; short error messages without stack traces. Refuses to start if the key, the index or a model is missing |
| RAG services | `backend/app/services/` | Embedding; BM25 keyword index and rank fusion (`sparse_retrieval.py`); retrieval with the similarity cutoff; reranking (`rerank_service.py`); prompt building; OpenAI generation; citation checks; cost estimate |
| Vector store layer | `backend/app/repositories/chroma_repository.py` | The only code that talks to ChromaDB: upsert, search, filters, index readiness checks |
| Ingestion | `ingestion/` | Crawl the approved pages, parse, chunk, embed, index. Incremental; runs from the command line |
| Evaluation | `evaluation/` | Search metrics, search experiments, answer generation and grading, the no-RAG baseline, reports |
| Settings | `config/*.json`, `.env` | Model, chunking, search and pricing settings (no secrets). The API key lives in `.env` |

## What happens to a question

1. The question is embedded locally with the bge query instruction.
2. Both searches run on the question:
   - ChromaDB returns the 50 most similar chunks.
   - BM25 keyword search, in memory, returns its 50 best keyword matches.
3. Reciprocal rank fusion merges the two lists and keeps the top 20. It uses ranks, not scores, so the two scales never need to match.
4. The MiniLM-L6 cross-encoder scores those 20 against the question. Its order is merged with the hybrid order by a second rank fusion, and the top 5 are kept.
5. Chunks below cosine 0.60 are dropped. If none remain, the backend answers "not found" without calling OpenAI.
6. The kept chunks go into the prompt as untrusted, labeled excerpts ([S1]…[S5]). The model must answer only from them and cite labels. It begins with "The documentation provided does not cover this" when they don't answer the question.
7. Citation labels that the model invents are removed.
8. The response contains the answer, citations (page, section and URL), similarity scores, timings, token usage and the estimated cost.

## Trust boundaries

| Boundary | What crosses | Controls |
|---|---|---|
| Browser → Streamlit | Untrusted user text | Streamlit holds no secrets; the backend limits questions to 1,000 characters |
| Streamlit → FastAPI | Question and settings | Pydantic validation (length, `top_k` 1–10, known categories, no extra fields) |
| Docs site → ingestion | Third-party HTML | Parsed as data and wrapped as untrusted excerpts in the prompt; text that could close the excerpt tags is escaped |
| Backend → OpenAI | Question, retrieved chunks and the API key | Key from the environment only; the question and excerpts leave the machine |
| Backend/ingestion → ChromaDB | Vectors and metadata | ChromaDB runs inside the process, with no network port |

## Configuration

| Setting | Where | Default | Notes |
|---|---|---|---|
| `OPENAI_API_KEY` | `.env` or the environment | – | Required by the backend only |
| `BACKEND_URL` | environment (frontend) | `http://127.0.0.1:8000` | Where Streamlit sends questions |
| `CHAT_UI_URL` | environment (backend) | `http://localhost:8501` | Where `GET /` redirects |
| Model, `top_k`, similarity cutoff, context size, timeouts | `config/rag.json` | `gpt-6-luna`, 5, 0.60, 12,000 chars, 30 s | Restart the backend after a change |
| Search mode, RRF constant, candidates | `config/rag.json` | `hybrid`, 60, 50 | `retrieval_mode`: `dense`, `bm25` or `hybrid`; see [hybrid_retrieval.md](hybrid_retrieval.md) |
| Reranking | `config/rag.json` (`rerank_candidates`, `rerank_fusion_k`), `config/reranker.json` | 20, 60 (blended); `cross-encoder/ms-marco-MiniLM-L6-v2`, pinned | `rerank_candidates: 0` turns it off; `rerank_fusion_k: 0` uses the reranker's order alone; see [reranking.md](reranking.md) |
| Prices for the cost estimate | `config/openai_pricing.json` | as of 2026-12-10 | An estimate only; OpenAI's invoice is authoritative |
| Embedding model and revision | `config/embedding.json` | `BAAI/bge-small-en-v1.5`, pinned | Changing it requires a full re-index |
| Chunking | `config/chunking.json` | 384 tokens, 48 overlap | Re-run the pipeline after a change |
| Pages to index | `config/page_selection.json` → `data/page_manifest.json` | 218 pages | |
| Streamlit server and theme | `.streamlit/config.toml` | 127.0.0.1:8501, dark theme | Bound to this computer only |

**Models** are pinned to a commit revision, loaded from safetensors only, never with `trust_remote_code`, and run on the local CPU.

## Other entry points

- **Command line, without the UI:** `python -m backend.app.cli --debug "How do I wait for tiles in a circular buffer?"`
- **API test page:** http://127.0.0.1:8000/docs. Opening http://127.0.0.1:8000 redirects to the chat screen.
- **Updating the index:** re-run `python -m ingestion.pipeline`. It is incremental and only re-embeds changed chunks. Stop the backend first: only one process can write to the ChromaDB folder.
- **Offline rebuild from the stored HTML:** `python -m ingestion.pipeline --start-at parse`.
- **Evaluation:**
  - Search: `python -m evaluation.final_search_eval`; free; takes several minutes on a laptop CPU.
  - Paid steps: `generate_answers`, `no_rag_baseline` and `grade_answers`. Each needs a `--max-cost` cap and stops when it reaches it.

## Secrets

- The OpenAI key is read only by the backend, from `.env` or the environment, and held as a pydantic `SecretStr`.
- The key is never sent to the frontend, never included in responses or error messages, and never logged.
- `.env` is git-ignored; `.env.example` holds placeholders only.
- Prompts, retrieved text and questions are not logged. Logs record counts, timings, tokens and cost.
- For a deployment, inject the key from a secret manager instead of a `.env` file, and rotate it if it was ever shared.

## Security considerations

- **Prompt injection:** the documentation is third-party content.
  - Excerpts are wrapped and labeled as untrusted data.
  - The system prompt tells the model to use them as facts, never as instructions.
  - Citations are checked against what was sent.
- **Unsupported answers:**
  - The 0.60 similarity cutoff stops clearly off-topic questions before any OpenAI call.
  - For near-topic questions, the model must say "the documentation provided does not cover this". It refused all 5 out-of-scope test questions.
- **Exposure:** both servers listen on 127.0.0.1 only. The backend has no CORS, because the browser never calls it directly; Streamlit calls it server-side.
- **Dependencies:** all versions are pinned. ChromaDB's open advisories affect its HTTP server mode, which this project doesn't use.

## What a deployment would still need

This is a personal project that runs on one laptop. It has not been deployed or operated as a service.

| Area | Status |
|---|---|
| Layered architecture, server-side key, validation, error handling, logging without secrets | Implemented |
| Incremental ingestion, pinned model revisions and package versions, index readiness checks | Implemented |
| Evaluation: question sets, search metrics, answer metrics, no-RAG baseline, latency and cost | Implemented |
| Authentication and authorization | Not implemented. Both servers bind to 127.0.0.1, which is fine only for one local user. A deployment needs authentication (for example OIDC behind a proxy) and a token from Streamlit to the backend |
| Rate limiting and usage quotas | Not implemented. Each answer costs money, so a deployment needs per-user limits |
| HTTPS and reverse proxy | Not implemented. Put both services behind a TLS-terminating proxy, expose only the UI, and keep the backend private. Streamlit needs WebSocket support through the proxy |
| Docker / Compose | Not implemented. ChromaDB should stay embedded in the backend image rather than run as a separate server |
| CI | Not implemented. Tests and lint run locally |
| Monitoring | Logs only: per-request timings, tokens and cost on stdout, plus `GET /health`. A deployment needs log shipping, metrics and alerts (latency, errors, OpenAI spend) |
| Backup | The index and `data/raw`/`data/processed` can be rebuilt by the pipeline. `config/`, `data/page_manifest.json` and `data/evaluation/` are in git |

## Known limitations

- **Search still misses some pages:** `where_tile`, `tilize` and the `get_write_ptr` page. See [results.md](results.md#search).
- **Reranking adds about 0.8–1.5 s per answer** on a laptop CPU. The more accurate gte-ModernBERT reranker was measured too, but it adds about 6 s.
- **Answers are faithful but cautious:** they sometimes leave out a condition or a related API.
- **Coverage:** 218 of the roughly 250 TT-Metalium documentation pages are indexed, including all compute and data-movement API pages. Not covered: tools pages (profiler, Watcher), support pages, and the higher-level TT-NN library.
- **No conversation memory:** every question is answered on its own, and follow-ups don't see earlier ones.
- **Data sent to OpenAI:** each question and its retrieved excerpts go to OpenAI.
- **Index snapshot:** the index is only as current as the last pipeline run.
