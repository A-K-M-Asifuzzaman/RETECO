# Phase 1C independent validation: frozen plan

This plan was committed and pushed **before folds 1–4 were trained or scored**; the commit is the first one on `research/reteco-phase1c`. Results are added in a separate section below and must not change the plan.

## Why folds 1–4 are the confirmatory population

The idea of fusing the trained reranker with the first stage came from fold 0, after the Phase 1B gate had failed. Fold 0 therefore cannot confirm it.

**What was seen on fold 0 before freezing this plan:**

| Comparison on fold 0 | Result |
|---|---|
| Fusion (E) vs first stage (B) | +0.1007 [+0.071, +0.135] |
| Fusion (E) vs domain-aware fusion (C), from the smoke test of the frozen analysis script | +0.085 [+0.051, +0.126] |

No fold 1–4 reranker result exists yet. Only the first stage and domain-aware fusion have been scored on folds 1–4, in Phase 1B.

## Frozen configuration

### Reranker

| Item | Setting |
|---|---|
| Pretrained checkpoint | `BAAI/bge-reranker-base`, revision `2cfc18c9415c912f9d8155881c133215df768a70` |
| Training negatives | Arm A: 7 standard hard negatives per positive, drawn from the top 30 non-gold documents of the first stage |
| Negative files | `results/phase1b/negatives/arms_2a_f{1..4}.jsonl`, SHA-256 hashes in `arms_2a_stats.json`, re-verified on Kaggle |
| Loss | listwise softmax cross-entropy over 1 positive + 7 negatives |
| Optimization | 2 epochs, 8 groups per step, micro-batches of 2; AdamW lr 2e-5, weight decay 0.01, 10% linear warm-up then linear decay, gradient clip 1.0 |
| Precision and seed | fp16 autocast; seed 20270101 |
| Input | `src/reteco/xenc.py` budget: 512 tokens, question ≤ 64, passage ≥ 256, history most recent first |
| Scoring | reorders the first stage's top 100 |

- **Same settings as fold 0.** The unit arguments in `configs/phase1c_units.json` equal the fold-0 unit's arguments except `--fold` and `--save_model`.
- **Checkpoint saving.** `--save_model` now writes an fp16 copy and leaves the live model fp32, so inference is unchanged.
- **Fold 0 is reused, not retrained.** Its checkpoint was not saved in Phase 1B, and its scores are reused as-is.

### Systems compared (Track 2a train, out of fold, identical topics)

| | System | Candidate list |
|---|---|---|
| A | Official BM25 + conversation history | its own BM25 ranking |
| B | Frozen Phase 1A first stage, global weights, full depth (`scripts/p1b_first_stage_oof.py`) | B |
| C | Phase 1B domain-aware fusion (`scripts/fuse_domain_cv.py`; weights picked without the held-out fold) | its own fused ranking; R@100 0.897 vs B's 0.905 |
| D | Trained reranker alone | B's top 100 reordered, then B's tail |
| E | **Equal-weight RRF (k = 60) of D's list and B's list**; fixed, no tuning | B |

- **Candidate lists differ.** D and E reorder B's candidates. C's own top 100 is a different set, so E and C differ in both candidates and ordering.
- **Analysis code** is fixed in `scripts/p1c_analyze.py`.

## Statistical plan

- **Primary (confirmatory):** topics of folds 1–4 only.
- **Secondary (descriptive):** all five folds pooled, flagged as including the fold that suggested the hypothesis.
- **Metric:** official domain-macro nDCG@10 (topic scores pooled across folds, mean within domain, then over domains). MRR, R@10 and R@100 are reported alongside.
- **Uncertainty:** paired bootstrap stratified by domain and clustered by conversation, 10,000 resamples, 95% percentile interval, plus a sign-flip randomization p-value. Every comparison uses the same topics.
- **Primary comparison:** **E − C**, the fused reranker against the strongest first stage. Its interval is not multiplicity-corrected.
- **Secondary family, Holm-corrected:** E − B, E − A, D − B, D − C, C − B.
- **Exploratory, intervals with 2,000 resamples, no correction:** per-domain, per-turn (1, 2, 3, 4, 5+) and by evidence type (first turn / gold reused from earlier turns / only new gold).

## Decision gate (fixed)

Computed on the primary population:

| Outcome | Condition | Action |
|---|---|---|
| **PASS** | E − C 95% interval entirely above 0 | recommend freezing E as the Track 2a candidate configuration |
| **INCONCLUSIVE** | E − C point estimate > 0, interval includes 0 | report as is; no tuning campaign |
| **FAIL** | E − C point estimate ≤ 0 | keep the best validated first stage; stop expanding the reranker |

Whether E beats B is reported separately (E − B, Holm-corrected) and does not change the gate.

## Budget and scope

- **Budget:** at most 2 Kaggle GPU hours. The job refuses to start a unit that could not finish by 6,900 s and kills any unit still running then.
- **Out of scope:** dev, the hidden test set, OpenAI, the typed-negative A/B/C experiment and temporal TRACE.

---

## Results (added after the run; the plan above is unchanged)

- **Provenance.** Folds 1–4 were trained at the frozen commit `f6200db` (Kaggle `reteco-p1b-train` version 3), with 0 failed units and 0 skipped for budget. Fold 0 is reused from Phase 1B (version 2, code `0cd043c`). The analysis ran with `scripts/p1c_analyze.py` exactly as committed.
- **Primary population:** folds 1–4, 1,669 topics, 393 conversations.

| | System | nDCG@10 | MRR | R@10 | R@100 |
|---|---|---:|---:|---:|---:|
| A | BM25 + history | 0.4602 | 0.4747 | 0.5936 | 0.8357 |
| B | Global first stage | 0.4786 | 0.4903 | 0.6367 | 0.9066 |
| C | Domain-aware fusion | 0.5109 | 0.5285 | 0.6636 | 0.9035 |
| D | Trained reranker alone | 0.4463 | 0.4561 | 0.6173 | 0.9066 |
| E | **Reranker + first stage (RRF)** | **0.5658** | **0.5823** | **0.7230** | 0.9066 |

**Primary comparison:** E − C = **+0.0549 [+0.0361, +0.0738]**, p < 0.001, or +10.7% relative.

### Gate: PASS

The interval lies entirely above zero. Recommendation: freeze E as the Track 2a candidate configuration.

E also beats the global first stage on its own: E − B = +0.0872 [+0.0687, +0.1052], significant after Holm correction.

Details: `FIVE_FOLD_RESULTS.md`, `STATISTICAL_COMPARISONS.md`.
