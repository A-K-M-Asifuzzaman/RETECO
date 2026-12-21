# Phase 1B training implementation and pre-registration

Phase 1B asks one question: **does choosing hard negatives by constraint type help a trained reranker on Track 2a beyond negatives of the same difficulty?** Difficulty here means first-stage rank.

The design, gate and analysis below were committed before any Phase 1B GPU run. Results are added only in the other Phase 1B documents.

## Data and baseline

- **Split.** Track 2a train only: 2,113 topics in 10 domains, with the five grouped folds of `configs/folds_train_v1.json` (clustered by conversation). Dev is not opened in Phase 1B, and the hidden test set is not used.
- **Candidates and baseline.** The frozen Phase 1A first stage, scored strictly out of fold: each fold is fused with the weights the other four folds chose (`scripts/p1b_first_stage_oof.py`).
  - **Correction to Phase 1A.** Phase 1A reported this first stage as 0.4787. That figure fused each input's top 100 only, a shortcut used while fitting weights. The system Phase 1A actually froze and applied fuses full depth-1000 lists, and scores **0.4809** out of fold. Phase 1B compares against the applied system. The script reproduces both numbers topic for topic.
- **Labels.** Gold labels are used only to pick positives and to evaluate. Document IDs never reach a model.

## Input representation (`src/reteco/xenc.py`)

Phase 1A joined question and history into one string and let the tokenizer cut the longer side of the pair from its end. When the history is long, that deletes the **most recent** turns first, which are the ones a follow-up question depends on.

Phase 1B budgets tokens explicitly:

| Segment | Budget (512 total) |
|---|---|
| `Question: <current turn>` | first, at most 64 tokens |
| ` History:` + history units, oldest dropped first | whatever is left after the question and the passage floor; the most recent unit is always kept, cut at its end if it alone overflows |
| passage | at least 256 tokens (or all of itself when shorter), cut only at its end; it also gets any room history does not use |

- **History units.** A unit is one official `Q: …\nA: …` pair. In about 5% of histories the first unit is instead the organizers' "Earlier discussion covered: …" summary.
- **Uniform across arms.** All arms use this representation.
- **Diagnostic.** The old representation is run once (zero-shot and Arm A on fold 0) only to measure what the fix changes.
- **Tests** (`tests/test_xenc.py`, BERT and XLM-R tokenizers): long histories, empty history, follow-up references, passage truncation, the Phase 1A input losing the last turn, and document-ID rejection.

## Negatives (`scripts/build_arms.py`, `tests/test_arms.py`)

Negatives are remined from the corrected first stage, one file per held-out fold. The near-miss threshold ρ is calibrated for each (domain, fold) on training-fold gold only. Each training positive gets seven negatives in each arm.

| Arm | Negatives |
|---|---|
| A, standard | 7 drawn from the top 30 non-gold documents of the pool (QH) |
| B, typed | near-miss 3, context 2, sibling 1, QH 1; a type that runs short is filled from QH |
| C, rank-matched control | for each arm-B negative, one uniform draw among all non-gold pool documents in the same rank bin, regardless of type |

- **Rank bins:** 1–5, 6–10, 11–20, 21–30, 31–50, 51–100, 101–200, 201–1000, and outside the pool.
- **Why C is type-blind rather than untyped.** C picks without looking at type; it does not exclude typed documents. Excluding them cannot be done: near the top of the pool almost every non-gold document is a near-miss or a context document. A first build that excluded them gave C 870 negatives at ranks 1–10 against B's 5,910.
- **Never a negative:** gold, a document whose text equals a gold document's text (51 such twins), or an ID not in the corpus.
- **Same positives in every arm.** A positive trains only when every arm has seven negatives; all 17,184 fold-positives qualified.
- **Isolation:** held-out-fold conversations and dev topics never appear in a training file (asserted).
- **Selection files** are not in git. They are rebuilt by the script, and their SHA-256 hashes are in `results/phase1b/negatives/arms_2a_stats.json` and re-verified on Kaggle.

## Training (`scripts/train_reranker.py`)

Held constant across arms:

| Item | Setting |
|---|---|
| Backbone and starting checkpoint | one pinned checkpoint per backbone |
| Training data | the same positives in the same shuffled order |
| Loss | listwise cross-entropy over 1 positive + 7 negatives |
| Batch | 8 groups (64 pairs) |
| Optimizer | AdamW, weight decay 0.01, gradient clip 1.0 |
| Schedule | 10% linear warm-up, then linear decay |
| Length | 2 epochs |
| Precision | fp16 autocast |
| Seed | 20270101 |
| Input budget | 512 tokens |
| Inference depth | 100 |

Gradient accumulation over micro-batches is exact.

| Backbone | Revision | Learning rate |
|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d2` | 3e-5 |
| `BAAI/bge-reranker-base` | `2cfc18c9` | 2e-5 |

All GPU work runs on Kaggle (`scripts/make_train_kernel.py`).

## Pre-registered gate (one-fold probe, fold 0)

- **Pass condition.** MiniLM Arm A is trained on folds 1–4 and scores fold 0 out of fold. It must beat the first stage: its **reranker-alone** domain-macro nDCG@10 over the fold-0 topics minus the first stage's on the same topics must be **greater than 0**. If it passes, MiniLM is the backbone for the five-fold experiment.
- **If MiniLM fails:**
  - Diagnose with the other probe units: zero-shot vs trained, old vs new input, MiniLM vs base.
  - Apply one correction. The base backbone runs in the same probe so that this correction costs no extra session; it is consulted only if MiniLM fails.
  - If diagnosis points to a different cause, one other correction may be piloted on fold 0 instead.
  - If no corrected Arm A passes, the A/B/C experiment is not run.
- **Diagnostic only, not part of the gate:** fusion of the reranker with the first stage (equal-weight RRF).

## Pre-registered analysis (five folds)

- **Scoring.** Every topic is scored by the model that did not train on it. Per-topic nDCG@10, MRR and R@10 are pooled across folds and aggregated like the official metric: the mean over topics in each domain, then the mean over domains. Per-fold macro scores are not averaged.
- **Primary test: B − C.** Paired bootstrap stratified by domain and clustered by conversation, 10,000 resamples, 95% percentile interval, plus a sign-flip randomization p-value.
- **Decision rules, fixed in advance:**

  | B − C interval | Action |
  |---|---|
  | Entirely above 0 | Type carries information beyond rank. Investigate, and consider more seeds |
  | Includes 0, upper end below +0.01 | Stop treating typed negatives as the contribution |
  | Includes 0, upper end +0.01 or more | One further seed-based check if budget and deadline allow |

  A p-value above 0.05 is not read as evidence of no effect.
- **Secondary tests, Holm-corrected as one family:** B − A, C − A, and each of A, B and C against the first stage.
- **Exploratory:** per-domain results.
- **Costs reported:** training and inference time.
- **Budget:** at most 10 Kaggle GPU hours for Phase 1B. If the plan would exceed it, scaling stops and the remaining cost is reported.

## Side experiment: domain-aware fusion for Track 2 (standard engineering, no research claim)

- **Inputs:** the same four as the Phase 1A first stage, weights on the same grid.
- **Weights per domain:** chosen on training folds and shrunk toward the global weights by a prior of n0 topics. n0 is chosen by nested cross-validation from {0, 10, 30, 100, ∞}; ∞ is the frozen global first stage.
- **Comparisons:** scored out of fold on train against BM25 + history and against the frozen first stage. No dev evaluation.

## Outcome (added after the probe; nothing above was changed)

The gate failed:

| Fold-0 unit | Δ nDCG@10 vs first stage [95% CI] |
|---|---|
| MiniLM Arm A | −0.032 [−0.082, +0.024] |
| bge-reranker-base Arm A | −0.027 [−0.076, +0.029] |

The five-fold A/B/C experiment was not run. See `CONTROLLED_RESULTS.md` and `RESEARCH_VERDICT.md`.
