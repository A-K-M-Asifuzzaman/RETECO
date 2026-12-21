# RETECO (SemEval-2027 Task 1) — Technical Task Analysis

*Status: 2026-09-26. Every number below was either read from an official RETECO source (cited inline) or measured in this workspace (script named). Nothing is estimated unless marked "estimate".*

**Sources read.** The sources are:
- the official website (all pages: index, task, data, samples, evaluation, papers, participate, timeline);
- the RETECO GitHub repository at commit `5616900` ("Announce data v1.1"), including the whole `starter_kit/`, the curated sample data, `CITATIONS.bib` and the task proposal PDF;
- the Hugging Face dataset card;
- the TEMPO paper (arXiv:2601.09523v1);
- the RECOR paper (arXiv:2601.05461v1; Findings of ACL 2026);
- the upstream code repos `tempo-bench/Tempo` and `RECOR-Benchmark/RECOR`.

The repository has no open issues relevant to the data at the time of reading. The News table is the change log.

---

## 1. Dataset version (verified)

| Item | Value |
|---|---|
| HF repo | `DataScience-UIBK/RETECO-SemEval2027` |
| Version used | **v1.1** (released 25 Sep 2026) |
| Pinned revision | `c21e10ba8aa60eaa201f60fc4604364469c5ec17` (head of `main`, commit title "v1.1: deduplicate Track 1 corpora (gold preserved)") |
| Tags on the repo | `v1.0` → `b5251da…`, `v1.1` → `943c923…` (tag objects; the `main` head is the v1.1 content) |
| Size on disk | 3.0 GB |
| Local path | `data/reteco_v1.1/` (git-ignored) |
| Upstream provenance | TEMPO `tempo26/Tempo@f9df06c0…`, RECOR `RECOR-Benchmark/RECOR@d9faa639…` |

### v1.1 changes
- **Track 1 corpora deduplicated:** 1,654,055 → 1,167,159 documents (486,896 exact duplicates ignoring whitespace; −29.4%). The largest reductions are bitcoin −50%, cardano −46%, history −44% and monero −37%.
- **Gold is preserved:** when a duplicate group contains a gold document, the gold ID is the one kept. 92 gold IDs were merged, 57 duplicated qrels lines were merged, and 36 guidance records now hold more than one annotation for the same `doc_id`.
- **ID mapping:** `duplicate_map.json` (removed ID → kept ID) ships per Track 1 domain.
- **Unchanged:** queries, steps, splits, topic IDs and all of Track 2.
- **Comparability:** Track 1 scores are higher on v1.1 because duplicate copies no longer fill top-10 slots. Never compare v1.0 and v1.1 numbers.

---

## 2. Tracks and sub-tracks

| Sub-track | Input | Output | Official score | Topic id |
|---|---|---|---|---|
| **1a** Temporal retrieval | temporal query + domain corpus | ranked doc ids | query-level nDCG@10 | `id` (e.g. `124973_5`) |
| **1b** Step-wise temporal retrieval | query + supplied decomposed step + corpus | ranked doc ids per step | step-level nDCG@10 | `step_id` = `<qid>_step<n>` |
| **2a** Conversational retrieval | history + current turn + corpus | ranked passage ids | turn-level nDCG@10 | `<conv_id>_turn_<turn_id>` |
| **2b** Gold-passage generation | conversation + organizer gold passages | grounded answer | five LLM-judge dimensions (not ranked by nDCG) | turn_id |
| **2c** Full conversational RAG | conversation + corpus | ranking (≥10, for nDCG) + answer from **top-5** | nDCG@10; generation reported alongside | `<conv_id>_turn_<turn_id>` |

- **Track 1 relevance** (proposal §2): a passage is gold only if it is *topically relevant* **and** *temporally aligned*, meaning its time scope matches a required anchor period. "A passage containing an unrelated date does not count."
- **Track 2 relevance:** a passage is gold only if it supports the answer through multi-step inference, with discourse dependencies resolved against prior turns.
- **1b query strategies** allowed by the proposal: Step-Only, Query+Step, Query+All. The starter kit uses Query+Step: `f"{query}\n\nStep: {step_instruction}"`.

---

## 3. Data structure (measured: `scripts/profile_data.py` → `data/profile_v1.1.json`)

```
track1_tempo/<domain>/  documents.jsonl {id, content} · duplicate_map.json
                        examples_{train,dev}.jsonl {id, query, gold_ids, gold_answers}          (1a)
                        steps_{train,dev}.jsonl {id, query, steps[{step_id, step, step_instruction, gold_ids}]} (1b)
                        guidance_{train,dev}.jsonl {id, query_guidance{...}, gold_passage_annotations[...]}
                        qrels_{train,dev}.txt · qrels_steps_{train,dev}.txt  (TREC, binary)
track2_recor/<domain>/  documents.jsonl {doc_id, content}
                        benchmark_{train,dev}.json [{id, task, original_query, original_answer, turns[...], metadata}]
                        qrels_{train,dev}.txt
split_manifest.json     seed 20270101, per-domain id lists, provenance
```

**Turn record fields:** `turn_id`, `query`, `answer`, `subquestion_reasoning`, `subquestion_reasoning_metadata{target_information, relevance_signals, irrelevance_signals}`, `conversation_history` (the string "Q: … A: …" for all previous turns, or "No previous conversation."), and `gold_doc_ids`.

**Split sizes:**

| | train | dev |
|---|---:|---:|
| Track 1 queries | 1,211 | 519 |
| Track 1 steps (with gold) | 2,762 | 1,214 |
| Track 2 conversations | 496 | 211 |
| Track 2 turns | 2,113 | 858 |

**Split rules:** 70/30 per domain with seed `20270101`; the corpus is never split; Track 1 splits by query (steps nested inside); Track 2 splits by conversation.

### Track 1 per-domain (v1.1; medians over train)

| domain | docs | doc words | q words (train) | gold/query | train q | dev q | dev steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| bitcoin | 76,706 | 138 | 90.5 | 3 | 70 | 30 | 56 |
| cardano | 47,509 | 136 | 59 | 2 | 36 | 15 | 33 |
| economics | 74,692 | 150 | 122.5 | 3 | 58 | 25 | 51 |
| genealogy | 136,101 | 154 | 125 | 2 | 80 | 35 | 68 |
| history | 200,252 | 107 | 147 | 3 | 561 | 240 | 636 |
| hsm | 169,552 | 166 | 111 | 2 | 105 | 45 | 105 |
| iota | 9,680 | 157 | 61 | 4 | 7 | 3 | 8 |
| law | 36,110 | 145 | 109 | 3.5 | 24 | 11 | 23 |
| monero | 53,955 | 146 | 65 | 2.5 | 46 | 19 | 28 |
| politics | 135,207 | 149 | 148 | 3 | 105 | 45 | 119 |
| quant | 25,040 | 151 | 163 | 2 | 24 | 10 | 15 |
| travel | 158,771 | 138 | 127 | 3 | 70 | 30 | 52 |
| workplace | 43,584 | 145 | 165 | 2 | 25 | 11 | 20 |

**Observations:**
- **History dominates:** it holds 46% of dev queries (240 of 519) and 52% of dev steps. Domain-macro and topic-macro aggregation therefore diverge (see §5).
- **Queries are long:** the Stack Exchange title plus body, often with raw HTML such as `<p>` and `<a href>`, with a median of 60–165 words. Documents are short passages (median about 110–165 words).
- **Some plan steps are dropped:** steps with no gold are removed from `steps_*.jsonl`. `guidance` keeps the full LLM plan (train: 1,921 plan steps vs 1,421 kept in history). A system for 1b receives only steps that have gold.
- **Temporal intent is skewed:** labels come from `guidance.query_guidance.temporal_intent` and are dominated by `when`, `period_definition`, `timeline`, `ongoing_status` and `duration`.

### Track 2 per-domain

- **Sizes:** 11 domains; corpora range from 16,381 docs (drones) to 121,249 (earth_science). Queries have a median of 16–19 words and 1–3 gold per turn; the maximum turn index is 7–12.
- **Retrievable turns:** every train and dev turn has at least one gold document. Upstream skips turns with no gold, and three upstream gold IDs absent from the corpora were dropped from the qrels (listed in `split_manifest.json`).

### Guidance / annotation fields and their provenance (important for leakage — see §7)
| Field | Produced by | Sees gold? | Deployable at test time? |
|---|---|---|---|
| Track 1 `query_guidance` (intent, signals, events, anchors, reasoning class, plan `action`s, `retrieval_reasoning`, `quality_checks`) | GPT-4o, prompt "Use only the QUERY content (do NOT assume any passage)" (TEMPO App. B.2, Fig. 10) | **No** | **Yes**: reproducible by any LLM from the query alone |
| Track 1 plan → `gold_ids` mapping; which steps survive into `steps_*.jsonl` | construction pipeline | **Yes** | No (but 1b supplies the surviving steps) |
| Track 1 `gold_passage_annotations` (time scope, signals, tense) | GPT-4o on (query, gold passage) | **Yes** | No |
| Track 2 `subquestion_reasoning`, `…_metadata` (target info, relevance/irrelevance signals) | RECOR pipeline "for each selected document, we generate explicit reasoning explaining its relevance" (RECOR §3.2.2) | **Yes** | **Unknown**: not stated whether the test provides it |
| Track 2 `conversation_history` (previous Q and A) | the previous turns' answers are built from verified facts of gold docs | indirectly | **Yes**: the proposal says each test instance "preserves the full conversation history" |
| `gold_answers` (T1), `answer`, `original_answer` (T2) | Stack Exchange / pipeline | — | No (train-only supervision) |

---

## 4. Metrics

**Official:** binary nDCG@10 via `pytrec_eval` (`ndcg_cut_10`), macro-averaged. The retrieval leaderboard is independent of generation.

**Diagnostics**
- **Track 1:**
  - TP@10: position-weighted temporal precision.
  - TR@10: fraction of the top-10 that is temporally relevant.
  - TC@10: fraction of required periods covered.
  - nDCG|FC@10: nDCG over queries with TC=1.
  - Also MAP@10, R@10, MRR and per-domain results.
  - **On the hidden test these labels come from a frozen, human-checked LLM judge** (evaluation page). Offline, `starter_kit/ir_metrics.py` uses the qrels as the temporal-relevance oracle and the steps as periods. Offline TP/TR/TC are therefore gold-based proxies, **not** the judge-based numbers in the TEMPO paper (which used M=2 periods). The two must not be compared.
- **Track 2:** MAP@10, R@10, MRR, per-domain results, and turn depth (T1, T2, T3, T4, T5+).
- **Generation (2b/2c):** a GPT-4o judge scores five dimensions (correctness, completeness, relevance, coherence, faithfulness), each 1–5 and normalized as (s−1)/4. ROUGE-L, METEOR and BERTScore are diagnostics.

**Aggregation ambiguity (all three are used somewhere in the official material, so we report all three):**

| Scheme | Where it appears | Our name |
|---|---|---|
| mean over domains of per-domain means | starter-kit tables, TEMPO/RECOR papers | `domain_macro` |
| mean over all topics | participate FAQ ("macro-averaged over topics") | `topic_macro` |
| 1b: steps averaged within query, then over queries | evaluation page | `query_macro` |

Implementation: `src/reteco/evaluation.py`, tested in `tests/test_evaluation.py`. **Model selection uses domain_macro nDCG@10 on train folds** (§8), and all three are reported.

**Run-file handling (official):**
- Standard six-column TREC format.
- Missing topics score 0.
- Duplicate document IDs are dropped after the first occurrence.
- Unknown document IDs are discarded.
- The score column decides order; `pytrec_eval` breaks ties by doc ID.
- **Measured tie sensitivity:** reading the official BM25 run files by rank instead of by score moves Track 2 macro nDCG@10 by up to 0.0008. Our writers therefore emit strictly decreasing scores (`write_run`).

---

## 5. Baseline reproduction (measured)

The command is `starter_kit/official_baseline.py`, unmodified, run on all 24 domains for train and dev. Details:
- Setup: JDK 25, pyserini 2.4.0, gensim 4.4.0, pytrec_eval 0.5.
- Cost: wall time 1,583 s and peak RAM 11.8 GB on an Apple M3 Pro, CPU only.
- Outputs: runs and results are in `results/baselines_official/`, rescored with our evaluator (`eval_{train,dev}.json`) and registered as `T1A-BM25-001`, `T1B-BM25-001`, `T2A-BM25-001` and `T2A-BM25HIST-001`.

| Sub-track | split | ours (domain-macro) | published | topic-macro | query-macro | R@100 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|
| 1a | train | 0.1075 | 0.1075 | 0.0995 | — | 0.3362 | 0.1475 |
| 1a | dev | 0.1147 | 0.1147 | 0.1130 | — | 0.4043 | 0.1540 |
| 1b | train | 0.1024 | 0.1024 | 0.0940 | 0.0954 | 0.3919 | 0.0986 |
| 1b | dev | 0.1177 | 0.1177 | 0.1200 | 0.1184 | 0.4425 | 0.1167 |
| 2a (turn only) | train | 0.1837 | 0.1837 | 0.1990 | — | 0.5475 | 0.1899 |
| 2a (turn only) | dev | 0.1827 | 0.1827 | 0.1939 | — | 0.5561 | 0.1854 |
| 2a (+history) | train | 0.4539 | 0.4539 | 0.4924 | — | 0.8293 | 0.4693 |
| 2a (+history) | dev | 0.4379 | 0.4379 | 0.4857 | — | 0.8217 | 0.4620 |

**All eight published macro numbers are reproduced exactly**, as is every per-domain number in `BASELINE_RESULTS.md` we spot-checked (iota, drones, bitcoin, cardano, economics, genealogy).

**Diagnostics (dev, BM25)**
- 1a temporal proxies: TP@10 0.049, TR@10 0.040, TC@10 0.208, nDCG|FC@10 0.389.
- 2a+history by turn: T1 0.267, T2 0.548, T3 0.557, T4 0.566, T5+ 0.575.
- T1 equals the turn-only number because there is no history at T1.

**Reference points from the literature** (full public sets, v1.0 corpora, so not directly comparable):

| System | TEMPO nDCG@10 | RECOR nDCG@10 |
|---|---|---|
| DiVeR | 32.0 | .545 History / .584 History+Reasoning |
| E5-Mistral | 30.4 | — |
| SFR | 30.0 | .464 History+Reasoning |
| ReasonIR | 27.3 → 41.0 with GPT-4o reasoning expansion; 35.3 with "Normalized" temporal tags | .496 History / .552 History+Reasoning |
| Difficulty-gated fusion of reasoning views (CIKM 2026) | 0.297 / 0.303 (best backbones; oracle view selection 0.364) | — |

---

## 6. Structural diagnostics that shape the research direction (train split only)

All are reproducible via `scripts/sibling_stats.py`, `scripts/pool_oracle.py` and `scripts/diagnose_fp.py`.

1. **The 1a gold set is the union of requirement gold.** Step gold ⊆ query gold for 100% of queries. Step gold covers 79% of a query's gold on average, and equals it for 52% of queries. 83% of queries have at least 2 steps.
2. **Sibling requirements share most evidence.** 59% of a step's gold is also gold for a sibling step, and 86% of a turn's gold is also gold for another turn of the same conversation.
3. **Pool oracle.** Suppose the need-level evidence pool (all sibling gold) is ranked first in random order, with no ability to tell siblings apart. That scores **0.840 nDCG@10 on 1b and 0.839 on 2a** (0.894 using only the pool visible up to the current turn). Discriminating siblings has at most about 16 points of headroom. **The dominant problem is getting the need's evidence pool above the corpus negatives.**
4. **What BM25's top-10 false positives are:**
   - Never-gold documents make up 98.1% (1a), 96.6% (1b) and 89.1% (2a+history).
   - Sibling-requirement gold is only 1.2% (1b) and 7.9% (2a+history).
   - Among dated false positives for dated queries, 25.5% have no year within ±5 of any query year. This is a crude proxy for temporal violations.
5. **With history, errors become near-misses (analysis only).** This uses the published ID naming of the StackExchange-sourced Track 2 domains, and no system ever uses it.
   - Without history, 58% of never-gold false positives come from *other* conversations' negative pools, which are mostly topical errors.
   - With history, **70% come from the conversation's own purpose-built hard-negative pool**: documents mined by GPT-4o-generated "topically related but unhelpful" queries.
   - Better query formulation therefore turns topical errors into *near-miss* errors. This is the empirical motivation for the proposal (`docs/research_proposal_v1.md`).

6. **BM25 query-variant study (dev; variants fixed a priori).** Scripts: `scripts/run_bm25_variants.py`; paired tests from `scripts/compare_runs.py` (clustered stratified bootstrap, 5,000 resamples). Registered as `T1A-BM25CLEAN-001`, `T1B-BM25CLEAN-001`, `T1B-BM25STEP-001`, `T2A-BM25HISTQ-001`, `T2A-BM25WIN1-001`.

   | Variant | nDCG@10 (domain-macro) | Δ vs reference [95% CI], p |
   |---|---:|---|
   | 1a HTML-stripped query | 0.1249 | vs official 1a: +0.0102 [0.0034, 0.0176], p=0.001 |
   | 1b clean query + step | 0.1235 | vs official 1b: +0.0059 [0.0003, 0.0127], p=0.19 (topic-macro +0.0130, p<0.001) |
   | 1b step only | 0.1287 | vs 1b clean: +0.0052 [−0.043, 0.039], p=0.81 |
   | 2a turn + previous **questions** only | 0.2877 | vs turn only: +0.1050 [0.082, 0.128]; vs full history: −0.1502 [−0.175, −0.127] |
   | 2a turn + last Q/A only | 0.4038 | vs full history: −0.0340 [−0.046, −0.022] |

   **Reading:**
   - **Previous answers account for about 59%** (+0.150 of +0.255) of BM25's history gain on dev. The previous *answers* in `conversation_history` were composed from verified facts of the gold passages, and 86% of a turn's gold is shared with other turns (§6.2). The answer text is therefore close to a description of the conversation's evidence pool. It is a legitimate test-time input only if the hidden test ships the history with answers (open question §10.1). A system should report results with and without answers.
   - **Temporal query cleaning** gives a small but significant gain.

---

## 7. Known dataset issues and integrity risks (to report privately to the organizers)

1. **Track 2 document IDs encode labels.** In all five StackExchange-sourced domains (drones, hardware, law, medicalsciences, politics), gold IDs follow `<dom>_<conv>_doc_<n>`, while negatives are `<dom>_<conv>_google_neg_<n>` or `<dom>_<conv>_neg_<n>`. Every gold ID of every turn names its conversation. A system that parses IDs could score near-perfectly.
   - The six BRIGHT domains carry source-topic slugs (e.g. `human_monogamy/…`), which is a weaker version of the same leak.
   - **Policy here:** document IDs are opaque keys, never given to any model, feature or heuristic. Analysis-only uses are marked as such.
   - **Recommendation:** email the organizers before the evaluation phase, suggesting the hidden test (and ideally the corpus) use hashed IDs. *This is outward-facing, so the user should decide whether and how to send it.*
2. **Track 1 ID artifacts.** IDs look like `<domain>/<8-hex>_<4-digit index>`, and a query's gold IDs often have consecutive indices (e.g. `_0169`–`_0173`). They are not adjacent in file order (median file-position span ranges from about 4,400 to 118,000 lines depending on the domain). The same no-ID policy applies.
3. **Track 2 topic IDs collide across domains.** The BRIGHT-derived conversations are numbered from 0 in every domain, leaving 1,605 unique topic IDs for 2,971 turns (`0_turn_1` exists in six domains). A single pooled run file would be ambiguous. Everything here keys topics by (domain, topic_id). **Ask the organizers how the hidden-test submission is namespaced.**
4. **Privileged annotations.**
   - RECOR's "History+Reasoning" configuration appends `subquestion_reasoning` (`ablation_eval.py --append-reasoning`), which was generated with the gold passages in view. Its published gains (e.g. DiVeR .545 → .584) are therefore upper bounds, not deployable systems, unless the test inputs contain the field. **Open question for the organizers:** which turn fields are present in the hidden-test input?
   - Track 1 `query_guidance` is query-only, and therefore legitimate at test time if regenerated.
5. **Aggregation ambiguity** (§4) and **tie handling** (§4).
6. **Offline temporal diagnostics ≠ official temporal diagnostics** (§4).
7. **Near-duplicates remain.** v1.1 removed only exact (whitespace-insensitive) duplicates. Near-duplicates (punctuation or formatting variants) can still fill top-10 slots. Measuring this is future work (MinHash).
8. **The hidden test is new source material.** It has about 350 Track 1 queries and about 200 Track 2 turns, stratified across all 24 domains, drawn from unseen material and manually re-verified with at least 25% double annotation. It is **not known whether new test passages are appended to the released corpora or shipped as a new collection.** This matters for any index built now and for any model that memorizes corpus-specific features. **Ask the organizers.**

---

## 8. Leakage-safe protocol adopted

- **Train:** all fitting, tuning and model selection. For robust selection, use 5-fold *query/conversation-grouped* cross-validation within train, stratified by domain. Track 1 folds keep a query's steps together; Track 2 folds keep conversations together.
- **Dev:** touched only to measure frozen configurations. Each dev evaluation is logged in `experiments/registry.csv`, and the number of dev looks per method family is reported in the paper. **Hyperparameters are never selected on dev.**
- **Hidden test:** official submission only; never inspected, labeled or reverse-engineered.
- **Document IDs:** never used as model input or features (§7). **Privileged fields** (`subquestion_reasoning*`, `gold_passage_annotations`, plan-to-gold mappings, answers) are used only as *training-time* supervision or as explicitly labeled oracle upper bounds, never as test-time input unless the organizers confirm they are provided.
- **Corpus:** only the organizer-provided corpus is used for official runs (rule). External models and APIs are allowed if disclosed.

---

## 9. Submission requirements and rules (current)

- **Format:** runs are six-column TREC (`qid Q0 docid rank score run_id`). Generation output is UTF-8 JSONL with `turn_id` and `answer`. The platform schema and sample submissions will be released before evaluation.
- **Checks:** run `format_checker.py` on every file, with `--qrels` and `--corpus`.
- **Scope:** any subset of the five sub-tracks can be entered, with no penalty for entering one.
- **Disclosure:** all models, APIs, prompts and versions must be disclosed. Team limits, daily caps, hardware reporting and source-code requirements are still to be announced.
- **Dates:**

| Milestone | Date |
|---|---|
| Evaluation window | 10–31 January 2027 (the RETECO close may be earlier) |
| Papers | Feb 2027 (tentative) |
| Notification | Mar 2027 (tentative) |
| Camera-ready | Apr 2027 (tentative) |

- **Licensing:**
  - Corpus and Q&A text: CC BY-SA 4.0 (Stack Exchange share-alike).
  - RETECO annotations: CC BY 4.0.
  - TEMPO code: MIT.
  - RECOR code: see its LICENSE.
  - Do not redistribute hidden data or inferred gold labels.
  - Any cached corpus derivative we release (indexes, embeddings) must remain CC BY-SA with attribution. Default: do not release corpus-derived artifacts; release code and configs.

---

## 10. Open questions to send to the organizers (user decision)

1. Which Track 2 turn fields are in the hidden-test input (`conversation_history`? `subquestion_reasoning`? previous `answer`s)?
2. Are hidden-test passages appended to the released corpora, and will document IDs be anonymized?
3. How are Track 2 topic IDs namespaced in the submission, given the cross-domain collisions?
4. Which aggregation is official for the leaderboard: over topics, over domains, or over queries for 1b?
5. Will the Track 1 test provide `query_guidance`-style metadata, or only query text (1a) and query plus steps (1b)?
