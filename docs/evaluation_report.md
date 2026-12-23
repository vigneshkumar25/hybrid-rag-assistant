# Phase 1 evaluation report: naive RAG over the TT-Metalium documentation

Date: 2026-12-19. System: dense retrieval only (Phase 1), 69 documentation pages, 491 chunks.
> **Update 2026-12-20:** Phase 2 added BM25 keyword search and hybrid fusion, and the chatbot now uses hybrid search by default. The comparison is in [hybrid_retrieval.md](hybrid_retrieval.md). This report stays as the Phase 1 (dense) baseline.

All numbers come from `data/evaluation/results/evaluation_report.json`, which
`python -m evaluation.build_report` rebuilds from the run files listed at the end.

## Summary

| Question | Answer |
|---|---|
| Does search find the right page? | In the top 5 for 90% of answerable questions (95% CI 77–96%), first for 75% |
| Does the text sent to the model hold the answer? | For 93% of questions (automatic check); 90% when read by hand |
| Are answers correct? | 23 correct, 13 partly correct, 4 incorrect out of 40 (correct 58%, CI 42–72%; correct or partly 90%) |
| Does it invent things? | No unsupported claim found in 38 answers (faithfulness 1.00) |
| Does it refuse what the docs don't cover? | 5 of 5 out-of-scope questions refused |
| Speed and cost | 1.3 s median, 3.1 s at p95; $0.00022 per answer ($0.22 per 1,000 questions) |

**Main weaknesses:**
- **Search misses questions about exact API names.** Short API reference pages lose to long tutorial chunks, so the model is never shown the page it needs.
- **Answers are terse and cautious.** They sometimes leave out a condition or step that the excerpts do contain.

Both are fixable. Keyword-plus-dense (hybrid) search is the Phase 2 plan and already fixes the API-name misses in isolation. The second weakness is a prompt change.

## 1. Dataset

- **45 questions**, in `data/evaluation/questions.jsonl`; readable copy in `docs/evaluation_questions.md`:
  - 35 questions answered by one page;
  - 5 that need two pages;
  - 5 out of scope: 2 off-topic (for example, the capital of France) and 3 near-domain (GELU and `transpose_tile`, which are not indexed, and hardware price).
- **Answerable questions by category:** common kernel APIs 7, compute APIs 9, data movement 8, getting started 7, host APIs 9.
- **Ground truth for each question:**
  - the expected page or pages;
  - a one- or two-sentence reference answer;
  - "answer words" that the retrieved text must contain.
- **Who wrote it:** the assistant, from the indexed pages. The user's review of the questions is still to be confirmed.
- **Limitation:** the questions were written after reading the pages, so their wording is closer to the documentation than real users' questions would be. Treat the retrieval numbers as an upper bound.

## 2. Model and configuration

| Setting | Value |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` at revision `5c38ec7c405e`, 384 dimensions, local CPU, bge query instruction |
| Chunks | 491; 384-token target with 48 tokens of overlap, max 510, section-aware, code kept with its explanation |
| Vector store | ChromaDB in-process, cosine, HNSW (top 10 identical to exact search, checked in M6) |
| Retrieval | dense top 5; chunks below cosine 0.60 are never sent to the model; none left = "not found" without an OpenAI call |
| Context | at most 12,000 characters, labeled [S1]…[S5] (never exceeded in this run) |
| Generation | OpenAI `gpt-6-luna`, Responses API, max 1,200 output tokens, default temperature |
| Grader | OpenAI `gpt-5.4-mini`, one structured call per answerable question |

## 3. Retrieval metrics (40 answerable questions, free)

| Group | n | hit@1 | hit@5 | MRR@10 | answer@5 |
|---|---|---|---|---|---|
| **All answerable** | 40 | **0.75** | **0.90** | **0.83** | **0.93** |
| One page | 35 | 0.77 | 0.91 | 0.84 | 0.94 |
| Two pages | 5 | 0.60 | 0.80 | 0.70 | 0.80 |
| Compute APIs | 9 | 0.89 | 1.00 | 0.94 | 1.00 |
| Host APIs | 9 | 0.89 | 1.00 | 0.94 | 1.00 |
| Getting started | 7 | 0.86 | 1.00 | 0.93 | 0.86 |
| Data movement (NoC) | 8 | 0.50 | 0.75 | 0.63 | 0.88 |
| Common kernel APIs (circular buffers, arguments) | 7 | 0.57 | 0.71 | 0.64 | 0.86 |

**How to read these:**
- **hit@k:** an expected page is among the top k chunks.
- **MRR:** 1 divided by the rank of the first expected page.
- **answer@5:** all of the question's answer words appear in the 5 chunks the model receives.
- **Recall@5** (share of a question's expected pages found) is 0.88. hit@3, hit@5 and hit@10 are all 0.90: when search misses, it misses completely.
- **Retrieval failure rate** (no expected page in the top 5): 10%.

**Margins:** with 40 questions, one question moves a score by 2.5 points. The 95% intervals are hit@1 0.60–0.86, hit@5 0.77–0.96 and answer@5 0.80–0.97.

**The "not found" cutoff:**
- Answerable questions scored between 0.71 and 0.89, against 0.46 and 0.53 for the off-topic ones. So 0.60 separates them cleanly, and any value up to 0.71 keeps every answerable question.
- Near-domain questions score 0.69–0.76, as high as real ones. The cutoff can't catch them, so the prompt must make the model refuse them.

**Search variants tried (step 3, free, nothing changed in the chatbot):**

| Variant | hit@1 | hit@5 | MRR | answer@5 | vs dense: wins / losses |
|---|---|---|---|---|---|
| Dense (current) | 0.75 | 0.90 | 0.82 | 0.93 | – |
| Dense, no query instruction | 0.75 | 0.90 | 0.82 | 0.90 | 0 / 1 |
| Dense, max 2 chunks per page | 0.75 | 0.90 | 0.82 | 0.88 | 0 / 2 |
| Dense, max 1 chunk per page | 0.75 | 0.90 | 0.83 | 0.85 | 0 / 3 |
| BM25 keyword only | 0.85 | 0.93 | 0.88 | 0.93 | 3 / 3 |
| Hybrid (dense + BM25, RRF k=60) | 0.82 | 0.90 | 0.86 | 0.90 | 1 / 2 |
| Hybrid, max 2 per page | 0.82 | 0.93 | 0.87 | 0.88 | 0 / 2 |
| Hybrid, max 1 per page | 0.82 | 0.97 | 0.88 | 0.85 | 1 / 4 |

None of these differences is statistically significant (sign test, all p ≥ 0.25). So dense search stays for Phase 1. What the variants show:
- **Capping chunks per page hurts:** the answer is often in the second chunk of the same page.
- **BM25 and dense search fail on different questions:**
  - BM25 finds the `cb_*` and multicast API pages that dense search misses;
  - dense search wins on general questions such as "What is TT-Metalium?".

  That complementarity is the case for Phase 2's hybrid search. Its weighting should be tuned on a larger question set, not these 40.

## 4. Answer and context metrics (all 45 questions)

These are RAGAS-style metrics, computed by `evaluation/grade_answers.py` with `gpt-5.4-mini` as the grader. Answer relevancy uses the local bge model.

| Metric | Score | Meaning |
|---|---|---|
| Faithfulness | **1.00** | share of the answer's claims supported by the excerpts the model saw |
| Answer relevancy | 0.79 | how closely questions generated from the answer match the real question; refusals count as 0 |
| Context precision | 0.89 | useful excerpts ranked above useless ones |
| Context recall | 0.85 | share of the reference answer's facts present in the excerpts |
| Correctness | 23 correct / 13 partly / 4 incorrect | against the reference answer |
| Cites an expected page | 35 of 40 | |
| Out-of-scope refused | 5 of 5 | 2 by the 0.60 cutoff (no OpenAI call), 3 by the model |
| Answer failure rate | 10% incorrect; 43% not fully correct | |

**Grader check:** before trusting the grader, I compared it with my own verdicts on 7 answers. It agreed exactly on 5 and was one notch stricter on 2 (good → partly, partly → incorrect). It was never more lenient. The correctness counts therefore lean strict.

## 5. Latency, tokens and cost

All 45 questions, with the model already loaded.

| Stage | p50 | p95 | max |
|---|---|---|---|
| Embed question (local CPU) | 82 ms | 94 ms | 108 ms |
| Vector search | 10 ms | 11 ms | 14 ms |
| OpenAI generation (43 calls) | 1,274 ms | 3,007 ms | 3,641 ms |
| **End to end** | **1,331 ms** | **3,089 ms** | **3,746 ms** |

| Tokens per generated answer | p50 | p95 | max |
|---|---|---|---|
| Input | 1,517 | 1,940 | 2,040 |
| Output | 112 | 369 | 460 |

| Cost | Value |
|---|---|
| Mean per answer | $0.00022 |
| Per 1,000 questions | about $0.22 |
| This run, generation | $0.0096 for 43 calls |
| This run, grading | $0.11 |
| Whole evaluation, including the earlier 10-question check and grader calibration | about $0.14 |

The costs are estimates from the token counts and the 2026-12-10 price table; OpenAI's invoice is authoritative. Generation accounts for almost all latency, and search is negligible. The first question after a backend start is slower, because the embedding model loads in about 9 s.

## 6. Representative cases

**Successful:**

| ID | Question | Answer (shortened) | Cited |
|---|---|---|---|
| q02 | How is a 32x32 tile stored in memory? | Four 16×16 faces, each contiguous, laid out one after another; for bfloat16 at 0x1000 the faces start at 0x1000, 0x1200, 0x1400, 0x1600 | Tiles |
| q22 | Why does matmul need `compute_kernel_hw_startup` with `SrcOrder::Reverse`? | Matmul maps in0 to SrcB and in1 to SrcA, so the startup call must reverse the source order while inputs are passed in natural order | matmul_block, compute_kernel_hw_startup |
| q31 | How many semaphores can each core have? | Up to eight 4-byte semaphores, aligned to `L1_ALIGNMENT` | CreateSemaphore |
| q43 | How do I apply GELU with `gelu_tile`? (not indexed) | "The documentation provided does not cover this: none of the excerpts describe `gelu_tile`…" | (correct refusal) |
| q41 | What is the capital of France? | "Not found in the indexed documentation", with no OpenAI call (best score 0.46) | – |

**Failed or weak:**

| ID | Question | What happened | Verdict |
|---|---|---|---|
| q38 | Which circular buffer calls do the producer and the consumer make? | Search returned tutorials and host-side pages; the model honestly said "not covered" | incorrect (search) |
| q03 | Recommended way to install the dependencies? | Right page, wrong sections: the TT-Installer section was not retrieved, so the model said "not covered" | incorrect (search) |
| q16 | How do I send the same data to a rectangular grid of cores? | All 5 chunks came from one tutorial; the answer describes the tutorial's scheme but never names `noc_async_write_multicast` | incorrect (search) |
| q40 | Difference between `add_tiles` and `add_binary_tile`? | Both API pages were retrieved, but the answer hedged and never stated the key difference (circular buffers vs registers) | incorrect (generation) |
| q32 | How many Tenstorrent devices are available? | Correct (`GetNumAvailableDevices`), but leaves out `GetNumPCIeDevices`, which was in the excerpts | partly (generation) |

## 7. Failure analysis: where the 17 not-fully-correct answers come from

| Source | Questions | Evidence |
|---|---|---|
| Crawling | none | all 69 approved pages fetched and validated (M3) |
| Parsing | none seen | no answer failed because of broken text or a lost code block |
| Chunking | contributes to q38, q16 | API reference pages are one short chunk each, while tutorial chunks are long and rich in context words, which pulls dense search toward tutorials |
| Embedding / retrieval | q03, q14, q16, q38 (key fact missing); q05, q06, q10, q21 (part missing) | dense similarity does not weight exact API names; one tutorial can fill all 5 slots (q16). BM25 found the missing pages for q03, q16 and q38 |
| Context construction | none | no context was cut by the 12,000-character limit; no invalid citation labels |
| Generation | q40 (incorrect); q01, q17, q23, q26, q29, q32, q33, q35 (partly) | the fact was in the excerpts but the short, cautious answer left out a condition or a second API; no invented facts |
| Evaluation ground truth | softens several "partly" verdicts | some reference answers include secondary details (for example, q29's MetalEnv binding, q35's core {0,0}); the grader was one notch stricter than a human on 2 of 7; the questions were written from the pages |

**Overall:**
- **Search** causes 3 of the 4 incorrect answers and limits most of the partial ones.
- **Generation** is faithful but sometimes too brief.
- **The model never invented** an API, a fact or a citation.

## 8. Suggested improvements, in order

1. **Hybrid search (Phase 2, needs approval):** BM25 plus dense search, fused with RRF. It directly targets the API-name misses (q03, q16, q38). First grow the question set to about 100–150, mostly generated from chunks and spot-checked, so the weighting isn't tuned to 40 questions.
2. **Prompt change for completeness:** ask the model to include every condition, initialization step and related API that the excerpts give. It targets the 8 "partly" answers. Measure it with the same grader, at about $0.12 per full run.
3. **Index the remaining ~165 API, lab and example pages,** for example the activation functions. Questions like the GELU one would then be answerable instead of refused. Then re-run the evaluation, because the scores will change.
4. **Optional:**
   - a cross-encoder reranker after hybrid search;
   - limiting near-duplicate chunks (42 near-duplicate pairs were found in M4);
   - logging real questions locally to grow the test set.

## 9. Reproducing

```
python -m evaluation.retrieval_eval                     # free
python -m evaluation.retrieval_experiments              # free
python -m evaluation.generate_answers --max-cost 0.05   # paid, about $0.01
python -m evaluation.grade_answers --max-cost 0.30      # paid, about $0.11
python -m evaluation.build_report                       # free
```

Run files used for this report, in `data/evaluation/results/`:
- `retrieval_20261213T152804Z.json`
- `experiments_20261219T152857Z.json`
- `answers_20261219T153337Z.json`
- `grades_20261219T153503Z.json`
- grader calibration: `grades_20261219T153134Z.json`

The human review notes are in `review_20261213.md`. OpenAI answers and grades vary slightly from run to run; retrieval results are deterministic.
