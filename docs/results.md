# Results

Measured 2026-12-22 and 2026-12-23 on the setup the chatbot ships with:
- **Search:** hybrid (BM25 + dense with reciprocal rank fusion), then the MiniLM cross-encoder reranker blended with the hybrid order.
- **Index:** 218 pages, 850 chunks.
- **Models:** answers by `gpt-6-luna`, graded by `gpt-5.4-mini`.

Every run, with its command, data and cost, is in [experiment_log.md](experiment_log.md): steps 24 and 27–30.

## Question sets

| Set | Size | Used for |
|---|---|---|
| Hand-written ([evaluation_questions.md](evaluation_questions.md)) | 62: 57 answerable, 5 out of scope | Search and answers. Test set: never used for tuning |
| Generated from the original 69 pages | 69 | Search only; used for tuning |
| Generated from the 149 pages added later | 149 | Search only; checks the new pages |

## Answers: this chatbot vs the same model without retrieval

Both columns answer all 62 hand-written questions. The no-RAG baseline gets the same model and a prompt that gives no excerpts: answer from your own knowledge, or say "I don't know".

| Measure (57 answerable questions unless noted) | No RAG | This chatbot |
|---|---|---|
| Correct / partly correct / incorrect | 7 / 38 / 12 | **32 / 21 / 4** |
| Correct (95% CI) | 12% (6–23%) | **56% (43–68%)** |
| Claims supported by the documentation (faithfulness) | 39%¹ | **98%** |
| Answers with at least one unsupported claim | 54 of 57 | 4 of 56² |
| Answer relevancy | 0.79 | 0.76 |
| Context precision / recall | – | 0.80 / 0.87 |
| Answer cites a correct page | – | 51 of 57 |
| Off-topic questions refused (of 5) | 3 | **5** |
| Median / p95 answer time | 4.2 / 9.8 s | 2.1 / 3.4 s |
| Cost per answer | $0.00044 | $0.00025 |

¹ Checked against the 6 most relevant sections of the correct pages, at most 3,000 tokens. A claim that is true but stated elsewhere counts as unsupported, so 39% is a lower bound.
² q52 was refused, so it has no claims to check.

**Paired on the same 57 questions:**
- The chatbot is correct where the baseline is not on 30 questions; the reverse happens on 5. Exact sign test p = 0.00002.
- The baseline sounds relevant (relevancy 0.79), but almost every answer mixes in details the documentation doesn't support.
- The chatbot is faster: without excerpts, the model spends longer reasoning.

**Where the chatbot does worse** (q06, q12, q14, q16, q30, q38, q54): it sticks to the excerpts and leaves out details the bare model knows. One of them, q54 (`tilize`), is a search miss (see Known misses). On q12 it said the excerpts don't link the write address to `cb_reserve_back`.

## Search

Answerable questions only; free to run (`python -m evaluation.final_search_eval`).

| Question set | Right page ranked 1st | Right page in top 5 | MRR@10 | nDCG@5 | Answer words in the 5 chunks sent to the LLM |
|---|---|---|---|---|---|
| 57 hand-written | 72% | 91% (95% CI 81–96%) | 0.79 | 0.80 | 95% |
| 69 generated, original pages | 88% | 100% | 0.93 | 0.95 | 97% |
| 149 generated, new pages | 88% | 96% | 0.92 | 0.93 | 96% |

**Search modes compared** (right page in top 5 / MRR@10 / answer words in top 5):

| Mode | 57 hand-written | 69 generated | 149 new pages | Search time |
|---|---|---|---|---|
| Dense only | 0.86 / 0.77 / 0.84 | 0.96 / 0.86 / 0.94 | 0.97 / 0.91 / **0.98** | 7 ms |
| BM25 only | 0.89 / 0.79 / 0.86 | 0.97 / **0.94** / 0.93 | 0.95 / 0.91 / 0.95 | 3 ms |
| Hybrid (RRF) | 0.86 / 0.78 / 0.89 | 0.99 / 0.93 / 0.97 | 0.97 / **0.94** / 0.97 | 14 ms |
| **Hybrid + reranker (shipped)** | **0.91** / 0.79 / **0.95** | **1.00** / 0.93 / 0.97 | 0.96 / 0.92 / 0.96 | 1.0–1.8 s |

- No mode wins everywhere.
- The reranker helps most on the hand-written questions, which are phrased like a user would ask. On the API reference pages, plain dense search is as good.
- None of the differences between modes is statistically significant at these sizes.

**Known misses:**
- `where_tile`: dense search finds it, but BM25 drops "where" as a stopword.
- `tilize`: the page never says what the function does.
- The `get_write_ptr` page.

## How much to trust these numbers

- **Optimistic for real users:** the questions were written from the indexed pages.
- **Small sample:** with 57 questions, a percentage is uncertain by about ±10–13 points.
- **Run-to-run noise:** an earlier run of the same setup gave 37 of 56 correct; this one gives 32 of 57.
  - 16 verdicts changed, almost all between "correct" and "partly".
  - 5 of them had exactly the same excerpts, so the answer model or the grader varies.
  - Read "correct" as 32–37 of 57. "Correct or partly" is stable at 53 of 57 (93%).
  - The RAG vs no-RAG gap is far larger than this noise.
- **The grader is an LLM.** On a 7-answer check against a human reviewer it agreed 5 times and was stricter the other 2 times.

## Detailed reports

- [evaluation_report.md](evaluation_report.md): Phase 1, dense retrieval, the first 45 questions.
- [hybrid_retrieval.md](hybrid_retrieval.md): Phase 2, dense vs BM25 vs hybrid.
- [reranking.md](reranking.md): the expanded index, the reranker bake-off, and why the reranker's order is blended.
- [experiment_log.md](experiment_log.md): every step in order, including failed runs and costs.
