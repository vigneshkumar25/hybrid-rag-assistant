# Phase 2: hybrid retrieval (BM25 + dense, reciprocal rank fusion)

Date: 2026-12-20. Index: 69 pages, 491 chunks (unchanged from Phase 1).

> **Update 2026-12-22:** the index now has 218 pages and the chatbot reranks hybrid results with a local cross-encoder. See [reranking.md](reranking.md). This report describes Phase 2 as measured.

Numbers come from `data/evaluation/results/phase2_comparison.json`, which `python -m evaluation.build_report` builds; the commands are listed at the end.

## Outcome

- **Hybrid search is built and is now the chatbot's default** (`retrieval_mode: "hybrid"` in `config/rag.json`), by the owner's decision. Dense-only and BM25-only remain one setting away.
- **The measurements do not show hybrid as better overall.** On the 40 hand-written answerable questions:
  - hybrid made the fewest wrong answers (2, against 4 for dense) and never refused an answerable question;
  - it found the expected page slightly less often than dense (hit@5 0.88 vs 0.90) and its context precision was lower (0.82 vs 0.89).

  All differences come down to 1–4 questions, which is within noise for 40 questions (sign test p = 1.0).
- **BM25 alone ranked best** (MRR 0.90 vs 0.82 for dense) but refused two general questions and was the only mode that added facts not in the excerpts (faithfulness 0.97).
- **Cost of the extra complexity:**
  - one 87-line module and one pure-Python library (`rank-bm25` 0.2.2);
  - about 4 ms more search time per question, out of about 1.4 s in total;
  - about 0.2 s more backend startup.

## 1. Why combine keyword and dense search

**Sparse retrieval (BM25)** scores a chunk by the exact words it shares with the question:
- rare words count more (inverse document frequency);
- repeated words count with diminishing returns;
- long chunks are penalized.

It is precise for identifiers and exact terms, which are frequent in this documentation (`cb_reserve_back`, `noc_async_write_multicast`, `CreateCircularBuffer`). It fails when the question uses different words from the documentation, or when its words are common ("What is TT-Metalium?" matches the Install page, where "TT-Metalium" appears many times).

**Dense retrieval** (bge-small embeddings in ChromaDB) compares meaning. It finds a chunk that says "wait until the consumer frees space" for a question about "blocking until the buffer has room", even with no word in common. It blurs exact identifiers, though: in Phase 1 it ranked long tutorial chunks above the short API pages that name the function.

**Why combining them may improve recall:** the two fail on different questions. In Phase 1, dense search missed the multicast, producer/consumer and runtime-argument API pages, and BM25 found all three. BM25 missed "What is TT-Metalium?" and the `get_write_ptr` question, and dense search found both. Merging the two candidate lists can recover what either one misses, provided the fusion keeps the right chunk in the top 5.

## 2. How reciprocal rank fusion works

Each retriever returns its own ranked list: the top `candidate_k` = 50 chunks. RRF gives every chunk a fused score:

```
score(chunk) = sum over the rankings that contain it of 1 / (k + rank)
```

Then it sorts by that score. A chunk missing from a list gets nothing from that list.

**The constant k (`rrf_k`, 60 by default) sets how much the top ranks dominate:**
- With k = 60, rank 1 is worth 1/61 = 0.0164 and rank 10 is worth 1/70 = 0.0143. Positions matter only a little, so **agreement between the two lists matters most**: a chunk ranked 5th by both (2/65 = 0.031) beats a chunk ranked 1st by only one (0.016).
- A small k (for example 10) makes the first ranks count much more: 1/11 against 1/20.
- 60 is the value from the original RRF paper (Cormack et al., 2009). It is the common default.

**Why ranks rather than scores:** cosine similarity lives in about 0.4–0.9 here. BM25 scores are unbounded (0 to 20 and more) and depend on the query's length and wording. Adding or averaging them would need a calibration that changes with every question. RRF uses only positions, so it needs no score normalization and no weights, and one retriever with an unusual score scale cannot swamp the other.

**The trade-off:** because agreement wins, a chunk that only one retriever finds can drop out even if it was that retriever's first choice. That is exactly how hybrid lost `get_write_ptr` (q12) and "What is TT-Metalium?" (q01).

## 3. Implementation

| Part | Where | Notes |
|---|---|---|
| Query processing | `backend/app/services/sparse_retrieval.py` (`tokenize`) | Lowercase words without stopwords. Identifiers count whole and by part (`cb_wait_front` → `cb_wait_front`, `cb`, `wait`, `front`; `CreateCircularBuffer` → also `create`, `circular`, `buffer`) |
| BM25 | `SparseIndex` (rank-bm25 `BM25Okapi`, k1 = 1.5, b = 0.75) | Indexes each chunk's page title, heading path, API names and text. Built in memory from the ChromaDB records at startup (491 chunks: about 0.2 s) |
| Dense | unchanged: ChromaDB HNSW, cosine | |
| Fusion | `reciprocal_rank_fusion`; `RetrievalService` | The top `candidate_k` of each retriever, fused, then cut to `top_k` (5) |
| Similarity gate | unchanged | Every returned chunk keeps the cosine similarity of its vector to the question. Chunks below 0.60 never reach the model, and with none left the answer is "not found" without an OpenAI call. Applies in every mode |
| Settings | `config/rag.json` | `retrieval_mode` (dense, bm25, hybrid), `rrf_k` (60), `candidate_k` (50) |

Category filters apply to both retrievers. `GET /health` and the chat screen's sidebar show the active mode.

## 4. Results on the Phase 1 evaluation set

40 answerable questions, plus 5 out of scope. Same index, same embedding model, same prompt and model (`gpt-6-luna`), same grader (`gpt-5.4-mini`). Expected pages are the relevance labels.

### Retrieval quality and speed (free)

| Metric | Dense | BM25 | Hybrid (RRF, k=60) |
|---|---|---|---|
| Recall@5 (expected pages found) | 0.88 | **0.90** | 0.85 |
| Recall@10 | 0.89 | **0.93** | 0.89 |
| Precision@5 (top-5 chunks from an expected page) | 0.44 | **0.47** | 0.47 |
| Precision@10 | 0.32 | **0.34** | 0.34 |
| MRR@10 | 0.82 | **0.90** | 0.84 |
| nDCG@5 (page-level) | 0.82 | **0.88** | 0.82 |
| nDCG@10 | 0.83 | **0.89** | 0.84 |
| hit@1 / hit@5 | 0.75 / 0.90 | **0.88 / 0.93** | 0.80 / 0.88 |
| Answer words in the top 5 | 0.93 | 0.93 | 0.90 |
| Retrieval latency, p50 (search only) | 4.6 ms | **0.8 ms** | 8.2 ms |

**Definitions:**
- **nDCG** counts the first chunk of each expected page, so filling the top 5 with one page earns nothing extra.
- **Retrieval latency** excludes the query embedding, which is the same for every mode.

**Against dense, question by question:**

| Mode | Gains | Losses | Sign test |
|---|---|---|---|
| BM25 | q10, q16, q38 | q01, q12 | p = 1.0 |
| Hybrid | q38 | q01, q12 | p = 1.0 |

**By question type:**
- **Questions naming an API (14):** every mode finds the page in the top 5. BM25 and hybrid rank it higher (MRR 0.95 and 0.93, against 0.89).
- **The other 26 questions:** hit@5 is 0.85 for dense, 0.88 for BM25 and 0.81 for hybrid.

**Tuning set:** I also scored 69 questions generated by `gpt-5.4-mini` from one chunk per page (`questions_generated.jsonl`; $0.06), used only for tuning. The ranking order is the same: MRR 0.91 for dense, 0.97 for BM25, 0.95 for hybrid. 38 of the 69 name an API, which favors keyword search.

The tuning grid covered `rrf_k` ∈ {10, 30, 60, 100} × `candidate_k` ∈ {20, 50, 100}:
- MRR ranged from 0.951 to 0.964;
- k = 10 scored best on the tuning set but changed nothing on the test set;
- `candidate_k` made no difference.

The standard k = 60 and 50 candidates were kept.

**Similarity gate rules:** I compared the current per-chunk rule with a best-chunk-only rule. They gave identical results in every mode on both sets:
- no question lost its answer words;
- the same off-topic questions were refused.

The per-chunk rule was kept.

### Answer and context quality (paid)

| Metric | Dense | BM25 | Hybrid |
|---|---|---|---|
| Correct / partly / incorrect | 23 / 13 / 4 | **26** / 11 / 3 | 23 / 15 / **2** |
| Answer faithfulness | **1.00** | 0.97 (outside facts in 5 answers) | **1.00** |
| Answer relevancy | **0.79** | 0.76 | 0.77* |
| Context precision | **0.89** | 0.87 | 0.82 |
| Context recall | 0.85 | **0.88** | 0.83 |
| Answerable questions wrongly refused | q03, q38 | q01, q28 | **none** |
| Out-of-scope questions refused | 5/5 | 4/5** | 5/5 |
| Cites an expected page | 35 | **36** | 34 |
| End-to-end latency, p50 / p95 | **1.33 s** / 3.09 s | 1.49 s / 3.41 s | 1.36 s / 3.20 s |
| Cost per answer | $0.00022 | $0.00023 | $0.00023 |

\* Two hybrid answers (q14, q38) were graded as refusals, which scores relevancy 0. With the corrected labels below they count as partial answers. They were not re-graded, so hybrid's relevancy is slightly understated.

\*\* BM25's answer to the `transpose_tile` question did refuse in substance, but it didn't open with the standard sentence, so it was labelled "answered". See the labelling fix below.

**What the answers show:**
- **Hybrid fixes the multi-page producer/consumer question.** It retrieves `cb_reserve_back` and `cb_push_back`, so the answer now names the producer calls instead of saying "not covered". It also answers the install question (q03) correctly with the TT-Installer script, where dense search had refused.
- **Hybrid loses two pages that only dense search found:**
  - "What is TT-Metalium?" (q01): the answer is graded "partly";
  - `get_write_ptr` (q12): the answer is graded "incorrect", because it evades the question.
- **BM25's contexts are dominated by short API pages.** On questions that need an explanation, the model filled gaps from its own knowledge (q02, q21, q26, q29, q37). In the other modes it did not. Hybrid's only flagged claim (q14) is a statement that the excerpts lack the read call, not an outside fact.
- **End-to-end latency is almost entirely OpenAI generation.** The retrieval differences of a few milliseconds don't show.

### Labelling fix (part of Phase 2)

An answer used to count as "not covered" only if it started with exactly "The documentation provided does not cover this". The model sometimes opened a full refusal differently, and sometimes opened a half-answer with that sentence plus "…fully". Two changes:
- **The prompt** now asks for that exact sentence only when nothing can be answered. A partial answer must answer first and name the gap afterwards.
- **The check** accepts the exact sentence in any formatting (bold, or followed by ":" or "."), and rejects openings such as "…does not cover this fully" or "…does not cover the exact syntax".

The saved answers were re-labelled with the new check, at no cost: hybrid q14 and q38 became answered (partial), and nothing else changed. The new prompt's effect on fresh answers hasn't been measured yet; that needs another paid run of about $0.12 per mode.

## 5. Is the added complexity justified?

**Measured:** not clearly. Hybrid is not better than dense on retrieval metrics, and its answer-level advantages (fewer wrong answers, no wrong refusals) rest on 2–3 questions. That is too few to separate from grader noise. BM25 alone ranks best, but it is the least faithful and fails general questions, so it is not a safe default.

**Decided:** the owner chose hybrid as the default. It never invented facts (faithfulness 1.00), it made the fewest wrong answers, and its costs are small. The setting can be switched back to `dense` with one line if wider use shows otherwise.

**What would settle it:** a larger set of real user questions, paraphrased rather than written from the pages. The hand-written questions share the documentation's wording, which flatters keyword search. A reranker is the obvious next experiment, but it was not started: Phase 2 stops here.

## 6. Reproducing

```
python -m evaluation.generate_questions --max-cost 0.11          # paid, about $0.06 (tuning set)
python -m evaluation.compare_retrieval                           # free
python -m evaluation.generate_answers --mode bm25 --max-cost 0.03     # paid, about $0.01
python -m evaluation.generate_answers --mode hybrid --max-cost 0.03   # paid, about $0.01
python -m evaluation.grade_answers --answers <answers file> --max-cost 0.20   # paid, about $0.11 each
python -m evaluation.build_report                                # free
```

Phase 2 OpenAI spend: $0.30 in total (questions $0.06, answers $0.02, grading $0.22).

Run files in `data/evaluation/results/`:
- `compare_20261219T155313Z.json`
- `answers_20261219T160721Z_bm25.json`, `grades_20261219T161106Z_bm25.json`
- `answers_20261219T160912Z_hybrid.json`, `grades_20261219T161258Z_hybrid.json`
- the dense run from Phase 1: `answers_20261219T153337Z.json`, `grades_20261219T153503Z.json`
