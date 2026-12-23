# Experiment log: how every result was reached

Every evaluation step in order: goal, data, command, result, decision, cost and output files. Failed and stopped runs are included. Result files are in `data/evaluation/results/`. Topic reports: [evaluation_report.md](evaluation_report.md) (Phase 1), [hybrid_retrieval.md](hybrid_retrieval.md) (Phase 2), [reranking.md](reranking.md) (expanded index and reranker).

**Owner rule (2026-12-22):** every step is recorded here as it happens.

## How the scores are computed

| Score | How it is computed | Tool |
|---|---|---|
| hit@k | Share of answerable questions with a chunk from an expected page in the top k | `evaluation/retrieval_eval.py` (free) |
| MRR@10 | Mean of 1/rank of the first expected-page chunk (0 if it isn't in the top 10) | same |
| recall@k, precision@k, nDCG@k | Recall: expected pages found. Precision: chunks from expected pages among the top k. nDCG: ranking quality, counting the first chunk per page | same |
| answer@5 | All "answer words" of the question (copied from the page) appear in the top 5 chunks, the text the LLM receives | same |
| Correct / partly / incorrect | The grader model compares the answer with the reference answer | `evaluation/grade_answers.py` (paid, `gpt-5.4-mini`) |
| Faithfulness | Share of the answer's claims supported by the excerpts sent to the LLM | same |
| Answer relevancy | Cosine similarity (bge) between the question and 3 questions the grader writes from the answer | same |
| Context precision / recall | Precision: RAGAS average precision of relevant chunks. Recall: share of the reference answer covered by the chunks | same |
| Refusal | The answer starts with the exact sentence "The documentation provided does not cover this" (`is_not_covered`), or no chunk passes the 0.60 gate | `backend/app/services/prompt_builder.py` |
| Significance | Exact sign test on questions that changed, plus Wilson 95% intervals | `evaluation/compare_retrieval.py` |

## Question sets

| File | Questions | Written by | Used for |
|---|---|---|---|
| `data/evaluation/questions.jsonl` | 45 at first. 47 since 2026-12-20 (q43/q44 became answerable, q46/q47 added). 62 since 2026-12-22 (q48–q62 about new pages) | The assistant, from the pages; owner skim pending | The final comparison (test set) |
| `data/evaluation/questions_generated.jsonl` | 69, one per original page (g01–g69) | `gpt-5.4-mini`; answer words checked verbatim | Tuning and a second check (dev set) |
| `data/evaluation/questions_new_pages.jsonl` | 149, one per page added in A (n01–n149) | `gpt-5.4-mini`, same method | Checking the new pages |

---

## Phase 1: dense RAG baseline (69 pages, 491 chunks)

### Step 1: search check, 2026-12-13 (free)
- **Goal:** does dense search put the right page and the answer in the top 5?
- **Data:** 45 hand-written questions (40 answerable, 5 out of scope).
- **Command:** `python -m evaluation.retrieval_eval`
- **Result:** hit@1 0.75, hit@5 0.90, MRR 0.83, answer@5 0.93. The 5 flagged questions were read by hand: 36 of 40 have the answer in the top 5, 2 partly, 2 missing (q16, q38). Off-topic questions score 0.46–0.69, so the 0.60 gate was kept.
- **Files:** `retrieval_20261213T150801Z.json` (first run), `retrieval_20261213T152804Z.json` (used), `review_20261213.md`.

### Step 2: 10 real answers read by hand, 2026-12-13 ($0.0025)
- **Goal:** first look at answer quality.
- **Command:** `python -m evaluation.generate_answers --ids ... --max-cost ...`
- **Result:** 7 good, 2 partly, 1 fail (q38, a search miss); no invented facts.
- **Files:** `answers_20261213T152948Z.json`, `review_20261213.md`.

### Step 3: search variants, 2026-12-19 (free)
- **Goal:** can a simple change fix the search misses?
- **Command:** `python -m evaluation.retrieval_experiments`
- **Result:** no variant significantly better. BM25 fixes the API-name misses but loses general questions.
- **Decision:** keep dense for Phase 1.
- **Files:** `experiments_20261219T152857Z.json`.

### Step 4: all 45 answers graded, 2026-12-19 ($0.14)
- **Grader calibration ($0.019):** the grader agreed with the human verdicts on 5 of 7 answers and was stricter on the other 2. File: `grades_20261219T153134Z.json`.
- **Result:** correct 23 / partly 13 / incorrect 4, faithfulness 1.00, relevancy 0.79, context precision 0.89, recall 0.85, out-of-scope refused 5/5, median 1.4 s, $0.00022 per answer.
- **Files:** `answers_20261219T153337Z.json`, `grades_20261219T153503Z.json`; report `evaluation_report.json` (`python -m evaluation.build_report`).

## Phase 2: hybrid search (BM25 + dense, RRF), 2026-12-19/20 ($0.30)

### Step 5: tuning questions ($0.06)
- **Command:** `python -m evaluation.generate_questions --max-cost 0.15`
- **Result:** 69 questions → `questions_generated.jsonl`.

### Step 6: dense vs BM25 vs hybrid search, plus RRF tuning (free)
- **Command:** `python -m evaluation.compare_retrieval`
- **Result:** test set hit@5: dense 0.90, BM25 0.93, hybrid 0.88. Best RRF setting on the dev set k=10 / 50 candidates, no gain on the test set.
- **Decision (owner):** keep k=60 and the per-chunk 0.60 gate.
- **Files:** `compare_20261219T155313Z.json`.

### Step 7: answers and grades for BM25 and hybrid ($0.24)
- **Result:** correct / partly / incorrect: BM25 26 / 11 / 3, hybrid 23 / 15 / 2, dense 23 / 13 / 4. None significant.
- **Decision (owner):** hybrid becomes the default (fewest wrong answers, faithfulness 1.00). Refusal label fixed to the exact sentence; prompt rule 4 changed (partial answers answer first).
- **Files:** `answers_20261219T160721Z_bm25.json`, `answers_20261219T160912Z_hybrid.json`, `grades_20261219T161106Z_bm25.json`, `grades_20261219T161258Z_hybrid.json`; report `phase2_comparison.json`.

## A: index the remaining pages, 2026-12-20 (free)

### Step 8: page selection and re-index
- **Goal:** cover the compute, data-movement and guide pages that were missing (relu, gelu, sqrt …).
- **Commands:**
  - `python -m ingestion.manifest`: 218 pages, 0 warnings;
  - `python -m ingestion.pipeline`: 850 chunks (353 on new pages), 369 vectors computed, self-check 850/850.
- **Excluded:** tools pages (profiler, Watcher), support and navigation pages.
- **Decision (owner):** "Do A and B".

### Step 9: test set updated
- **Change:** q43 (`gelu_tile`) and q44 (`transpose_tile`) became answerable; q46 (`ttnn.matmul`) and q47 (card power) added as out of scope.
- **Decision (owner):** "Convert them + add 2 new refusals".

### Step 10: search on the bigger index (free)
- **Command:** `python -m evaluation.compare_retrieval`
- **Result:** dense hit@5 0.88, MRR 0.78; hybrid hit@5 0.86, MRR 0.79, answer@5 0.91. More competing chunks lowered the scores slightly.
- **Files:** `compare_20261220T171945Z.json`.

## B: reranker, 2026-12-20/22

### Step 11: candidate models (free)
- **Method:** the Hugging Face API listed licence, size and whether custom code is needed.
- **Picked:** `cross-encoder/ms-marco-MiniLM-L6-v2` (91 MB) and `Alibaba-NLP/gte-reranker-modernbert-base` (598 MB). Both Apache-2.0, safetensors, pinned commits.
- **Rejected:** jina-reranker-v2 (non-commercial licence, custom code), Qwen3-Reranker (too slow on CPU), bge-reranker-base (1.1 GB).
- **Decision (owner):** bake-off of the two picked models.

### Step 12: bake-off, first attempt (stopped)
- **What happened:** `python -m evaluation.compare_rerank` finished MiniLM, then stalled for about a day on gte while the laptop slept. It saved only at the end, so all results were lost.
- **Fix:** the script now saves after each setup and keeps the computer awake.

### Step 13: timing probe, 2026-12-22 (free)
- **Result:** time per question with 20 / 40 candidates. MiniLM 0.8 / 1.5 s; gte 7.9 / 12.9 s.
- **Decision:** gte with 40 candidates dropped from the bake-off as impractical.

### Step 14: bake-off (free)
- **Command:** `python -m evaluation.compare_rerank` (setups minilm-20, minilm-40, gte-20; sets test 47, dev 69).
- **Result on the test set:**

  | Setup | hit@1 | hit@5 | MRR | answer@5 | Time added |
  |---|---|---|---|---|---|
  | Hybrid | 0.74 | 0.86 | 0.79 | 0.91 | none |
  | MiniLM, 20 | 0.83 | 0.91 | 0.86 | 1.00 | +0.8 s |
  | gte, 20 | 0.83 | 0.93 | 0.88 | 0.95 | +6.4 s |

  40 candidates gave nothing over 20.
- **Decision (owner):** MiniLM with 20 candidates.
- **Files:** `rerank_20261222T055458Z.json`.

### Step 15: answer check for MiniLM ($0.13)
- **Command:** `generate_answers --max-cost 0.03`, then `grade_answers --max-cost 0.17`.
- **Result:** 47 questions, correct 28 / partly 13 / incorrect 1 of 42 answerable, faithfulness 0.99, out-of-scope refused 4/5, median 2.3 s.
- **Caveat:** the index, the prompt and the test set also changed since Phase 2.
- **Files:** `answers_20261222T065501Z_hybrid-rerank.json`, `grades_20261222T065701Z_hybrid-rerank.json`.

### Step 16: were the new pages actually tested? (2026-12-22)
- **Finding:** only q43 and q44 of the 42 answerable test questions are about new pages, and the 69 dev questions are all about original pages.
- **Decision (owner):** measure the new pages, budget about $0.18.

### Step 17: questions about the new pages ($0.138)
- **Generated:** `python -m evaluation.generate_questions --skip-pages-of data/evaluation/questions_generated.jsonl --id-prefix n --out data/evaluation/questions_new_pages.jsonl --max-cost 0.15` → 149 questions, one per new page, none dropped. 87 of them name an API.
- **Hand-written (free):** q48–q62, 15 questions, each answer word checked against its page.
  - Topics: relu, sqrt, clamp, typecast, where, multiply with broadcast, tilize, three data-movement calls, common runtime arguments, `TT_METAL_RUNTIME_ROOT`, the FP32 accuracy guide, the Lab 3 multicast handshake and SFPI.

### Step 18: search on the new questions (free)
- **Command:** `python -m evaluation.compare_rerank --setups minilm-20 --sets test,new`
- **Result:**

  | Set | Measure | Hybrid | MiniLM |
  |---|---|---|---|
  | 149 new-page questions | hit@1 | 0.91 | 0.83 |
  | | hit@5 | 0.97 | 0.94 |
  | | MRR | 0.94 | 0.88 |
  | q48–q62 | hit@5 | 0.87 | 0.80 |

  On the new set, MiniLM moved the right page out of first place 19 times and into it 7 times (p = 0.029): it confuses look-alike API pages, such as `threshold_tile` for `log1p_tile`.
- **Files:** `rerank_20261222T101904Z.json`.
- **Decision (owner):** test two fixes first, for free.

### Step 19: two fixes, measured (free)
- **Fix 1:** blend the reranker's order with hybrid's by RRF (`rerank_fusion_k`).
- **Fix 2:** gte-ModernBERT.
- **Command:** `python -m evaluation.compare_rerank --setups minilm-20,minilm-20-f60,gte-20,gte-20-f60 --sets test,dev,new` (reranker scores cached, so blended setups reuse them).
- **Result:**

  | Setup | answer@5 test (57) / dev (69) / new (149) | hit@1 test / new | Time added |
  |---|---|---|---|
  | Hybrid | 0.90 / 0.97 / 0.97 | 0.72 / 0.91 | none |
  | MiniLM | 0.95 / 0.94 / 0.95 | 0.81 / 0.83 | +0.8 s |
  | MiniLM blended | 0.95 / 0.97 / 0.96 | 0.72 / 0.88 | +0.8 s |
  | gte | 0.95 / 0.97 / 0.99 | 0.86 / 0.95 | +6.3 s |
  | gte blended | 0.93 / 0.97 / 0.98 | 0.74 / 0.93 | +6.3 s |

  MiniLM blended vs hybrid on the test set: hit@5 +3 / −0.
- **Decision (owner):** MiniLM blended (`rerank_fusion_k: 60`): no hand-written question lost its page from the top 5, close to hybrid on API pages, answers about 2.3 s.
- **Files:** `rerank_20261222T121921Z.json`.

### Step 20: answer check on q48–q62 with the chosen setup ($0.045)
- **Commands:** `generate_answers --ids q48,...,q62 --max-cost 0.006` ($0.004), then `grade_answers --answers answers_20261222T151953Z_hybrid-rerank.json --max-cost 0.038` ($0.041).
  - The grader checks the cap before each call, so its last call went past the cap. It graded 14 of 15; q62 was answered but not graded.
- **Result (14 graded):**
  - correct 9 / partly 3 / incorrect 2;
  - faithfulness 1.00, no unsupported claims;
  - relevancy 0.69, context precision 0.73, recall 0.84;
  - median 2.8 s.
- **Both incorrect answers are search misses.** q52 (`where_tile`) and q54 (`tilize`): no setup has the page in its top 10. The bot correctly said "not covered" rather than guessing.
- **Partly correct:** q55, q57 and q61 each left out a detail.
- **Files:** `answers_20261222T151953Z_hybrid-rerank.json`, `grades_20261222T152117Z_hybrid-rerank.json`.
- **Spend for steps 16–20:** $0.184, about $0.004 over the approved $0.18.

## Improving the scores (2026-12-22, owner: "I want the RAG to give better scores")

**Owner's choice:** steps 1 (search fixes) and 2 (bigger embedding model), both free. Budget $0.30, but each paid run is asked first. Not chosen: chunk descriptions, prompt changes, final paid run.

### Step 21: why are where_tile and tilize missed? (free)
- **Method:** for each question, the rank of the expected page in dense search and BM25 alone, over all 850 chunks.
- **q52 `where_tile`:** dense rank **1**, BM25 rank 100.
  - "where" is in the BM25 stopword list, and the remaining words (tile, element, condition) match hundreds of chunks.
  - In hybrid, rank fusion favors chunks both searches find, so the page drops out of the top 20 and the reranker never sees it.
- **q54 `tilize`:** dense rank 363, BM25 rank 435.
  - The question says "convert row-major data … into tiles"; the page says only "Initializes the tilize operation", with no plain-language description. No word matches, and the meaning is too far.
- **Conclusion:** BM25 works. It finds API-name questions: hit@5 1.00 on those. It fails when a stopword is an API name, or when the page never states its purpose in plain words.

### Step 22: search fixes and bge-base, measured (free)
- **Code (all off by default until chosen):**
  - `SparseIndex(corpus, stopwords)` and `api_name_words(corpus)`: keep stopwords that are part of an API name;
  - `rerank_pool: union`: the reranker sees the top 10 of each search instead of the fused top 20;
  - `answer@8` added to the metrics, to test sending 8 chunks.
- **bge-base-en-v1.5:** pinned at a5beb1e3e68b, MIT licence, 768 dimensions, local. It's embedded in memory for the experiment; the stored index is untouched.
- **Command:** `python -m evaluation.improve_search` (10 variants × the 3 question sets).
- **Method:** choose on dev + new (218 generated questions), confirm on the 62 hand-written.
- **Words kept by the API-word rule:** a, and, at, from, i, not, or, to, where, with.
- **Result** (`improve_20261222T161449Z.json`; answer@5 = answer words in the 5 chunks sent today, answer@8 = in the top 8):

  | Variant (embedding / stopwords / pool) | Tune 218: hit@5 / answer@5 / answer@8 | Test 57: hit@5 / answer@5 / answer@8 |
  |---|---|---|
  | **small / all / fused (today)** | 0.972 / 0.963 / 0.977 | 0.912 / 0.947 / 0.965 |
  | small / api / fused | 0.963 / 0.954 / 0.968 | 0.895 / 0.930 / 0.965 |
  | small / none / fused | 0.968 / 0.954 / 0.959 | 0.877 / 0.947 / 0.947 |
  | small / all / union | 0.982 / 0.972 / 0.972 | 0.895 / 0.930 / 0.982 |
  | small / api / union | 0.972 / 0.963 / 0.968 | 0.877 / 0.912 / 0.982 |
  | small / none / union | 0.968 / 0.959 / 0.968 | 0.877 / 0.947 / 0.965 |
  | base / all / fused | 0.972 / 0.963 / 0.972 | 0.877 / 0.895 / 0.965 |
  | base / api / fused | 0.963 / 0.954 / 0.972 | 0.860 / 0.895 / 0.965 |
  | base / all / union | 0.982 / 0.972 / 0.982 | 0.860 / 0.912 / 0.965 |
  | base / api / union | 0.982 / 0.972 / 0.982 | 0.895 / 0.912 / 0.982 |

- **What changed:**
  - **Union pools** gained 2 of 218 tuning questions, but lost 1 test question at answer@5.
  - **bge-base** lost 1–4 test questions at answer@5 (p ≥ 0.375).
  - **The API-word rule** moved `where_tile` (q52) from outside the top 10 to rank 6–9, still outside the 5 chunks sent. Only base / api / union put it at rank 4.
  - **`tilize` (q54)** is missed by every variant.
  - **Gate:** bge-base gives off-topic questions lower similarity (q47 0.49 instead of 0.60), so q47 is refused. With bge-small, the near-domain q45 and q46 pass the gate either way.
- **Conclusion:** no variant is better on both question sets, and every difference is 1–4 questions. Search is close to its ceiling on these sets: the answer words reach the LLM for 95–97% of questions.
- **Decision:** keep today's defaults. The options stay in the code, off.
- **Still to do:** sending 8 chunks raises "answer words present" from 0.947 to 0.965 on the test set (0.982 with union). Whether that gives better answers needs a paid run.

### Step 23: where do the remaining errors come from? (free)
- **Method:** the grader's `context_recall` and `missing_from_context` fields for the 19 answers graded partly or incorrect, from steps 15 and 20 (56 graded).
- **10 had every needed fact in the excerpts but left details out of the answer:** q02, q17, q21, q23, q25, q29, q35, q38, q55, q57.
  - These are answer-writing problems, not search problems.
  - In q02 and q21 the grader also marked down extra details that weren't in the reference answer.
- **9 lacked facts in the excerpts:** q03, q05, q06, q12, q16, q40, q52, q54, q61. These are search or context problems.
- **Conclusion:** the answer prompt (completeness) is now the largest single lever, followed by sending more chunks and the chunk descriptions for pages such as `tilize`.

### Step 24: final search scores for every mode on today's index (free)
- **Owner's request:** "what is the final eval for now? for hybrid, dense and sparse and re ranker".
- **Command:** `python -m evaluation.final_search_eval`. Same 850-chunk index for all modes, on all three question sets. The reranker is MiniLM, blended, 20 candidates, as shipped.
- **Result** (`final_search_20261222T171020Z.json`): hit@5 / MRR / answer@5.

  | Mode | Test (57 hand-written) | Dev (69 generated, original pages) | New (149 generated, new pages) | Search time, median |
  |---|---|---|---|---|
  | Dense | 0.860 / 0.774 / 0.842 | 0.957 / 0.859 / 0.942 | 0.973 / 0.906 / 0.980 | 7 ms |
  | BM25 (sparse) | 0.895 / 0.794 / 0.860 | 0.971 / 0.943 / 0.928 | 0.953 / 0.914 / 0.953 | 3 ms |
  | Hybrid | 0.860 / 0.776 / 0.895 | 0.986 / 0.931 / 0.971 | 0.973 / 0.935 / 0.973 | 14 ms |
  | **Hybrid + reranker (shipped)** | **0.912** / 0.789 / **0.947** | **1.000** / 0.934 / 0.971 | 0.960 / 0.917 / 0.960 | 1.0–1.8 s |

- **Refusals:** every mode refuses the two off-topic questions (q41, q42) at the gate and refuses no answerable question. The near-domain questions (q45–q47) pass the gate and rely on the model.
- **Reranker timing:** 1.0–1.8 s per question in this run, against 0.8 s on the first measurement; the CPU speed varies between runs.
- **Answer quality** comes from earlier paid runs on different index versions and question sets, so it isn't directly comparable. See the table in the next section.

### Step 25: clean-up (2026-12-22, owner approved)
- **Deleted:**
  - `.mypy_cache/` (175 MB; mypy was dropped in D-026), `.pytest_cache/`, `.ruff_cache/` and every `__pycache__/`;
  - from the Hugging Face cache: the models tested but not chosen, gte-reranker-modernbert-base (575 MB) and bge-base-en-v1.5 (419 MB).
- **Check:** 137 tests pass. The backend starts offline in 12 s (850 chunks, hybrid, MiniLM blended), and a search for "What is TT-Metalium?" works, with Getting Started at ranks 4–5.
- **Note:** to re-run `compare_rerank` with gte, or `improve_search` with bge-base, run once with `HF_HUB_OFFLINE=0` so the models download again.

### Step 26: README results updated (2026-12-23)
- **What changed:** the README's results block was replaced with one "Evaluation results" section for the shipped setup:
  - search on all three question sets, from step 24;
  - answer grades from steps 15 and 20, with a footnote that step 15 predates the blend;
  - speed and cost;
  - the four search modes compared;
  - how much to trust the numbers.
- **Cost:** no new measurements.

## No-RAG baseline and documentation (2026-12-23)

Owner approved item 4: a no-RAG baseline plus one clean run of the shipped setup on all 62 questions, about $0.36.

### Step 27: no-RAG baseline answers ($0.031)
- **Goal:** show what retrieval adds over the bare model.
- **Script:** new `evaluation/no_rag_baseline.py`. The same model (gpt-6-luna) answers each question with no excerpts. The prompt says to answer from its own knowledge, never invent API names, and begin with "I don't know." when unsure or off-topic.
- **For grading,** each answer is stored with "gold excerpts": up to 6 sections of the expected pages, at most 3,000 tokens, ranked by similarity to question plus reference answer. So faithfulness here means "share of claims the official pages support". `grade_answers.py` now leaves context precision and recall empty in this mode, because there was no search to score.
- **First run, stopped:** stopped at q19 after 18 answers ($0.005). With no excerpts the model reasons longer; the chatbot's 1,200-token output limit went entirely on reasoning and no text came back. The baseline now gets 4,000 output tokens, so it gets a fair chance.
- **Second run:** `python -m evaluation.no_rag_baseline --max-cost 0.03`. All 62 answered for $0.026, none truncated, median 81 visible tokens per answer.
  - Refused the 3 clearly off-topic questions.
  - Answered both near-domain ones from memory: `ttnn.matmul` (q46) and "300 W" for the Blackhole p150a (q47).
- **File:** `answers_20261223T022147Z_no-rag.json`. The partial first run is `answers_20261223T021527Z_no-rag.json`, not used.

### Step 28: grading the baseline ($0.139)
- **Command:** `python -m evaluation.grade_answers --answers data/evaluation/results/answers_20261223T022147Z_no-rag.json --max-cost 0.16`
- **Result:**
  - correctness: 7 correct, 38 partly, 12 incorrect;
  - faithfulness to the official pages: 0.39;
  - 54 of 57 answers contain at least one claim the pages don't support; only 3 of 57 are fully supported;
  - answer relevancy: 0.79;
  - off-topic refused: 3 of 5;
  - median time: 4.2 s.
- **What it means:** without retrieval the model "sounds right", which is why relevancy is high, but most answers are vague or mix in unsupported details.
- **File:** `grades_20261223T022431Z_no-rag.json`.

### Step 29: clean run of the shipped setup on all 62 questions ($0.178)
- **Setup:** hybrid + MiniLM blended, 218-page index; first run of this setup on all 62 questions in one go.
- **Answers:** `python -m evaluation.generate_answers --max-cost 0.02` cost $0.0146 (`answers_20261223T022728Z_hybrid-rerank.json`).
- **Grading:** `python -m evaluation.grade_answers --answers <that file> --max-cost 0.17` cost $0.1634 (`grades_20261223T022951Z_hybrid-rerank.json`).
- **Result:**
  - correctness: 32 correct, 21 partly, 4 incorrect;
  - faithfulness: 0.98, with 52 of 56 answers fully supported;
  - answer relevancy: 0.76;
  - context precision / recall: 0.80 / 0.87;
  - off-topic refused: 5 of 5;
  - right page cited: 51 of 57;
  - median / p95 time: 2.1 / 3.4 s;
  - cost per answer: $0.00025.
- **Incorrect answers:**
  - q52 `where_tile` (wrongly refused) and q54 `tilize`: known search misses (step 21);
  - q06 (matmul work split);
  - q12 (L1 write address): it said the excerpts don't give the relationship to `cb_reserve_back`. The no-RAG model got q12 right from memory.

### Step 30: RAG vs no-RAG, and how noisy the grades are (free)
- **Paired comparison** on the same 57 questions:

| Measure | RAG better | RAG worse | Tie | Sign test p |
|---|---|---|---|---|
| Correct | 30 | 5 | 22 | 0.00002 |
| 3-level score | 33 | 7 | 17 | 0.00004 |
| Correct or partly | 11 | 3 | 43 | 0.06 |

- **Where RAG did worse:** q06, q12, q14, q16, q30, q38, q54. Mostly correct → partly: the chatbot sticks to the excerpts and leaves out details the bare model knows.
- **Run-to-run noise:** the earlier runs of this setup (steps 15 + 20) gave 37 of 56 correct; this run gives 32 of 57.
  - 16 verdicts changed, almost all between correct and partly.
  - 5 of the 16 had exactly the same excerpts, so the answer model or the grader varies, not the search. The other 11 had different excerpts: step 15 ran before the blend.
- **Conclusion:** read "correct" as about 32–37 of 57 (56–65%). Correct-or-partly is stable at 53 of 57 (93%). The RAG vs no-RAG gap is far larger than this noise.
- **Not done:** re-grading the same answers to separate grader noise from answer noise; another ~$0.16.

### Step 31: README rewritten, details moved, working notes kept private (2026-12-23)
- **README.md:** now a short pitch, about 900 words instead of about 2,900. It has:
  - what it does;
  - a demo-GIF placeholder (an HTML comment, so nothing breaks before the GIF exists);
  - one results table (no RAG vs this chatbot, from steps 28–29);
  - the architecture diagram;
  - three "what I learned" points;
  - quick start, tests, layout and limitations.
- **New docs/results.md:** every current number in one place:
  - RAG vs no RAG, with paired tests;
  - search per question set;
  - search modes compared;
  - known misses;
  - how much to trust the numbers.
- **New docs/operations.md:** components, request flow, trust boundaries, configuration, other entry points, secrets, security notes, deployment gaps, full limitations.
- **handover/:** added to `.gitignore` (owner: "I won't push that but I need that for my reference"). Files that would be public no longer point into it:
  - `config/chunking.json` and `config/embedding.json` notes;
  - `ingestion/__init__.py`, `ingestion/chunk_review.py` and `pyproject.toml` comments;
  - `docs/chunking_report.md` and the header of this log.
- **Private notes:** a local reference file was added under `handover/`; it is not in the repository.
- **Check:** 137 tests pass; ruff check and format are clean; every link in the README and the two new docs resolves, except the GIF still to be recorded.
- **Cost:** none.

### Step 32: early build reports made private, README cut to the minimum (2026-12-23, owner: "move to handover and lets have minimal info on the README")
- **Moved to `handover/`** (git-ignored, kept locally): `discovery_report.md`, `chunking_report.md`, `embeddings.md`, `vector_store.md`.
  - The scripts that write two of them (`ingestion/manifest.py`, `ingestion/chunk_review.py`) now write to `handover/`. They create the folder if it is missing.
  - The notes in `config/chunking.json` and `config/embedding.json` now give the reason in one line instead of pointing to those files.
- **README:** about 240 words. It keeps:
  - one-line description and demo-GIF placeholder;
  - stack and a one-line pipeline diagram;
  - a 3-row results table (no retrieval vs this chatbot);
  - run commands;
  - links to `docs/results.md` and `docs/operations.md`.
  - The "what I learned" points are in `docs/reranking.md` and `docs/results.md`.
- **Public `docs/`:** results, operations, evaluation questions, evaluation report, hybrid retrieval, reranking, this log.
- **Cost:** none.

## Answer quality per mode (all graded runs so far)

| Mode | Index | Questions graded | Correct / partly / incorrect | Faithfulness | Relevancy | Context precision / recall | Off-topic refused | Median time | Run (step) |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 69 pages | 40 | 23 / 13 / 4 | 1.00 | 0.79 | 0.89 / 0.85 | 5 of 5 | 1.3 s | step 4 |
| BM25 | 69 pages | 40 | 26 / 11 / 3 | 0.97 | 0.76 | 0.87 / 0.88 | 4 of 5 | about 1.4 s | step 7 |
| Hybrid | 69 pages | 40 | 23 / 15 / 2 | 1.00 | 0.77 | 0.82 / 0.83 | 5 of 5 | 1.4 s | step 7 |
| Hybrid + MiniLM, not blended | 218 pages | 42 (q01–q47) | 28 / 13 / 1 | 0.99 | 0.78 | 0.87 / 0.89 | 4 of 5 | 2.3 s | step 15 |
| Hybrid + MiniLM, blended (shipped) | 218 pages | 14 (q48–q61) | 9 / 3 / 2 | 1.00 | 0.69 | 0.73 / 0.84 | none asked | 2.8 s | step 20 |
| **Hybrid + MiniLM, blended (shipped), clean run** | 218 pages | 57 (all 62) | **32 / 21 / 4** | 0.98 | 0.76 | 0.80 / 0.87 | 5 of 5 | 2.1 s | step 29 |
| **No RAG (same model, no excerpts)** | none | 57 (all 62) | **7 / 38 / 12** | 0.39 (vs gold pages) | 0.79 | n/a | 3 of 5 | 4.2 s | step 28 |

These rows differ in index, question set and prompt version (rule 4 changed after step 7), so they are not a controlled comparison. A fair comparison would grade all four modes on today's index and all 62 questions: about $0.17 per mode, about $0.68 in total.

## OpenAI spend so far

| Part | Spend |
|---|---|
| Phase 1 | $0.14 |
| Phase 2 | $0.30 |
| B, MiniLM answer check (step 15) | $0.13 |
| New-page check (steps 17–20) | $0.18 |
| No-RAG baseline + clean shipped run (steps 27–29) | $0.35 |
| **Total** | **about $1.10** |
