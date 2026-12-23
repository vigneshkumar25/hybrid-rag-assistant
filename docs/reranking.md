# Expanded index and cross-encoder reranking

Date: 2026-12-22. Index: 218 pages, 850 chunks (was 69 pages, 491 chunks).
Search numbers: `data/evaluation/results/compare_20261220T171945Z.json` (expanded index, no reranker) and `rerank_20261222T055458Z.json` (bake-off). Answer numbers: `answers_20261222T065501Z_hybrid-rerank.json` and `grades_20261222T065701Z_hybrid-rerank.json`.

> **Update 2026-12-22, later the same day:** tests on the 149 newly indexed pages showed that MiniLM on its own made search worse on short API pages. The chatbot now **blends** the reranker's order with the hybrid order (`rerank_fusion_k: 60`). See section 7. Sections 1–6 describe the first measurement. Every step is listed in [experiment_log.md](experiment_log.md).

## Outcome

- **The index now covers 218 of the roughly 250 TT-Metalium pages.** That includes all compute API pages (gelu, relu, sqrt, transpose and more), the remaining data-movement pages, labs 2 and 3 and the environment-variables page. Tools pages (profiler, Watcher), support pages and TT-NN remain excluded.
- **The chatbot now reranks.** Hybrid search proposes 20 chunks. The local cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` then re-scores each chunk against the question, and the best 5 go to the similarity gate and the LLM. This was the owner's choice, made from the bake-off below.
- **Search improved on both question sets, but not significantly.** On the 42 answerable test questions:
  - right page ranked first: 74% → 83%;
  - right page in the top 5: 86% → 91%;
  - all answer words in the top 5: 91% → 100%.

  On the questions that changed, 3 improved and 1 got worse (sign test p = 0.63).
- **Answers improved, but the change can't be attributed to the reranker alone:** correct / partly correct / incorrect went from 23 / 15 / 2 to 28 / 13 / 1. The index and the refusal prompt also changed between the two measurements (section 4).
- **Cost:** about 0.8 s more per answer (median answer 2.3 s instead of 1.4 s), a 91 MB model and up to about 10 s more backend startup. No new library: `sentence-transformers` was already installed.

## 1. What a reranker does

The embedding model encodes the question and each chunk **separately**, so a chunk's vector is computed once, before any question is asked. That makes search fast, but the model never sees the question and the chunk together.

A **cross-encoder** reads the question and one chunk **as a single input** and outputs one relevance score. It can therefore weigh how the question's words relate to the chunk's words. The cost is one model run per (question, chunk) pair at question time, so it's used only on a short list. Here that list is the top 20 from hybrid search.

The similarity gate is unchanged: a chunk reaches the LLM only if its cosine similarity to the question is at least 0.60. The reranker only changes the order of the chunks, not this check.

## 2. Bake-off

Two free, local models were compared. Both use the Apache-2.0 licence, are pinned to a commit, load as safetensors only, use no remote code and run on the CPU:

| Model | Size | Parameters |
|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L6-v2` @ 233902d25c44 | 91 MB | 23 M |
| `Alibaba-NLP/gte-reranker-modernbert-base` @ f7481e605550 | 598 MB | 150 M |

**Test set** (42 answerable hand-written questions):

| Setup | Right page 1st | In top 3 | In top 5 | MRR | Answer words in top 5 | Rerank time, median / p95 |
|---|---|---|---|---|---|---|
| Hybrid, no reranker | 0.74 | 0.86 | 0.86 | 0.79 | 0.91 | none |
| + MiniLM, 20 candidates | 0.83 | 0.88 | 0.91 | 0.86 | **1.00** | **0.8 / 0.8 s** |
| + MiniLM, 40 candidates | 0.83 | 0.88 | 0.91 | 0.86 | 1.00 | 1.4 / 1.7 s |
| + gte-ModernBERT, 20 candidates | 0.83 | **0.93** | **0.93** | **0.88** | 0.95 | 6.4 / 7.2 s |

MRR (mean reciprocal rank) averages 1/rank of the first correct page, so 1.0 means the right page was always first. A 40-candidate gte setup was not run: a timing probe measured 12.9 s per question.

**Dev set** (69 questions generated from the pages, 38 of which name an API):

| Setup | Right page 1st | In top 5 | MRR | MRR, questions naming an API | MRR, other questions |
|---|---|---|---|---|---|
| Hybrid, no reranker | 0.88 | 0.97 | 0.93 | 0.96 | 0.89 |
| + MiniLM, 20 | 0.88 | 0.99 | 0.92 | **0.90** | 0.96 |
| + gte-ModernBERT, 20 | **0.99** | **1.00** | **0.99** | 0.98 | **1.00** |

What the numbers show:
- **Both rerankers fix general questions** that hybrid search ranked poorly, such as "What is TT-Metalium?" (q01), q10 and q28. On test questions that don't name an API, the right page reaches the top 5 for 77% without a reranker and 88% with one.
- **MiniLM is slightly worse on API lookups.** It moved the right page down for some questions that name an API, such as `noc_async_write`, `cb_push_back` and `matmul_block` on the dev set, and q22 and q32 on the test set. It's a general web-search model, not trained on C++ API text.
- **gte-ModernBERT is the most accurate,** but it adds about 6.4 s per answer on this laptop.
- **40 candidates gave nothing over 20,** only extra time.

**Choice (owner, 2026-12-22): MiniLM with 20 candidates.** It gives most of gte-ModernBERT's gain at an eighth of the added time.

## 3. Implementation

| Part | Where | What it does |
|---|---|---|
| Reranker | `backend/app/services/rerank_service.py` | `CrossEncoderReranker` wraps sentence-transformers `CrossEncoder` with a pinned revision, `use_safetensors` and `trust_remote_code=False`. The text it scores is the page title plus the chunk text |
| Settings | `config/reranker.json` | Model, revision, `max_length` 512, `batch_size` 16, CPU |
| Switch | `config/rag.json` `rerank_candidates` | 20 = on with 20 candidates; 0 = off (no model is loaded) |
| Pipeline | `RetrievalService.retrieve` | First-stage search (any mode) returns `max(top_k, rerank_candidates)` chunks; the reranker orders them; `top_k` are kept; the gate runs as before. Rerank time is reported separately (`timings_ms.rerank`) |
| Status | `/health` `reranker`, chat sidebar | Shows "hybrid search + reranker" |

## 4. Answer quality (paid check, $0.13)

All 47 test questions were answered with the new setup (`gpt-6-luna`) and graded with `gpt-5.4-mini`, the same grader as before. The comparison is with the Phase 2 hybrid run.

| Measure | Hybrid, 69-page index (Phase 2) | Hybrid + reranker, 218-page index |
|---|---|---|
| Answerable questions graded | 40 | 42 (q43 and q44 became answerable) |
| Correct / partly / incorrect | 23 / 15 / 2 | **28 / 13 / 1** |
| Correct, 95% interval | 0.42–0.72 | 0.52–0.79 |
| Faithfulness | 1.00 | 0.99 |
| Answer relevancy | 0.77 | 0.78 |
| Context precision / recall | 0.82 / 0.83 | 0.87 / 0.89 |
| Answerable questions wrongly refused | 0 | 0 |
| Out-of-scope questions refused | 5 of 5 | 4 of 5 |
| Answer time, median / p95 | 1.4 s / not recorded | 2.3 s / 4.1 s |
| Cost per answer | $0.00022 | $0.00024 |

Per question, on the 40 questions in both runs:
- **8 got better:** q01, q07, q10, q14, q16, q26, q32 and q37.
- **4 got worse:** q02, q03, q23 and q25, each from correct to partly.
- Sign test p ≈ 0.39, so this is not significant.

The newly answerable questions q43 (`gelu_tile`) and q44 (`transpose_tile`) are both correct.

Three things changed between the two runs, so the gain can't be credited to the reranker alone:
1. the index grew from 69 to 218 pages;
2. the refusal instruction changed (partial answers now answer first);
3. the test set changed (q43 and q44 became answerable, and q46 and q47 were added).

Failures and caveats:
- **q12** (`get_write_ptr`) is still incorrect. The answer says the excerpts don't explain the mechanism, although the right page was retrieved.
- **q46** (`ttnn.matmul`, which isn't documented) is counted as not refused. The answer describes TT-Metalium's own matmul and then states that `ttnn.matmul` is not documented. That's correct behaviour under the new partial-answer rule, but the label is "answered". It invented nothing.
- **q43** has one minor unsupported claim: that the init call should come before the tile call, which the page implies but doesn't state.

## 5. Is it worth it?

Yes, at this cost. Every measure moved the right way on both question sets except API lookups, which MiniLM sometimes ranks lower. All hand-written questions now have their answer words in the top 5. The price is about 0.8 s per answer and a 91 MB local model, with no new dependency and no data leaving the laptop.

Still unresolved:
- The test set is small: none of the differences is statistically significant.
- The questions were written from the pages, so real users' questions may score lower.

Next steps, if wanted:
- Real user questions, to measure what users actually ask.
- gte-ModernBERT, if 8 s answers are acceptable.
- Skip reranking for questions that name an API. Both question sets show this would help, but it's a rule tuned on these same questions.

## 7. Testing the new pages, and the fix (2026-12-22)

**The gap.** Only 2 of the 42 answerable test questions (q43, q44) were about the 149 new pages, so the numbers above barely tested them. Two question sets were added:
- **149 generated questions**, one per new page: `questions_new_pages.jsonl`, `gpt-5.4-mini`, $0.138. 87 of them name an API.
- **15 hand-written questions**, q48–q62 in `questions.jsonl`.

**The problem: MiniLM on its own hurts the new pages.**

| Set | Measure | Hybrid | Hybrid + MiniLM |
|---|---|---|---|
| 149 new-page questions | Right page 1st | 0.91 | 0.83 |
| | In top 5 | 0.97 | 0.94 |
| | MRR | 0.94 | 0.88 |
| q48–q62 | In top 5 | 0.87 | 0.80 |

On the new set it moved the right page out of first place 19 times and into it 7 times (sign test p = 0.03, significant). Most new pages are short API pages that look alike, and MiniLM mixes them up: for example, it ranked `threshold_tile` above `log1p_tile`, and `unary_ne_tile` above `negative_tile`. Keyword search matches the exact API name better.

**Two fixes, measured** (`rerank_20261222T121921Z.json`, free). "Blended" orders the 20 candidates by reciprocal rank fusion of the hybrid order and the reranker order, with k = 60, so neither list alone can move a chunk far.

| Setup | Answer words in top 5: test 57 / dev 69 / new 149 | Right page 1st: test / new | Time added |
|---|---|---|---|
| Hybrid alone | 0.90 / 0.97 / 0.97 | 0.72 / 0.91 | none |
| MiniLM | 0.95 / 0.94 / 0.95 | 0.81 / 0.83 | +0.8 s |
| **MiniLM, blended (chosen)** | **0.95 / 0.97 / 0.96** | 0.72 / 0.88 | **+0.8 s** |
| gte-ModernBERT | 0.95 / 0.97 / 0.99 | 0.86 / 0.95 | +6.3 s |
| gte-ModernBERT, blended | 0.93 / 0.97 / 0.98 | 0.74 / 0.93 | +6.3 s |

- **MiniLM blended** never pushed a hand-written question's page out of the top 5 (+3 / −0 against hybrid), and it's close to hybrid on the new pages.
- **gte-ModernBERT** is best everywhere, but answers would take about 8.5 s.
- **Choice (owner): MiniLM blended.**

**Answer check on q48–q62 with the chosen setup** ($0.045; 14 of 15 graded, because the spending cap stopped the grader before q62):

| Measure | Score |
|---|---|
| Correct / partly / incorrect | 9 / 3 / 2 |
| Faithfulness | 1.00 (no unsupported claims) |
| Answer relevancy | 0.69 |
| Context precision / recall | 0.73 / 0.84 |
| Answer time, median / p95 | 2.8 s / 5.5 s |

**Failures:**
- **Both incorrect answers are search misses,** not model errors. For q52 (`where_tile`) and q54 (`tilize`), no setup has the page in its top 10. Hybrid returns the bitwise pages, and the Tiles and lab pages, so the bot correctly answered "not covered" instead of guessing. These two pages are the clearest remaining search gap.
- **Partly correct:** q55, q57 and q61 each left out a detail.

## 6. Reproducing

```bash
python -m ingestion.manifest                 # 218 pages from config/page_selection.json
python -m ingestion.pipeline                 # crawl, parse, chunk, embed, index
python -m evaluation.compare_retrieval       # free: dense / bm25 / hybrid
python -m evaluation.compare_rerank          # free: bake-off (about 25 min on this laptop)
python -m evaluation.compare_rerank --setups minilm-20,minilm-20-f60,gte-20,gte-20-f60 --sets test,dev,new   # free: the fixes (about 35 min)
python -m evaluation.generate_answers --max-cost 0.03     # paid
python -m evaluation.grade_answers --answers <file> --max-cost 0.17   # paid
```
