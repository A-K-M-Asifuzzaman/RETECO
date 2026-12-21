# Next action after Phase 1B

## One recommended action

**Confirm the trained reranker fused with the first stage on all five folds, then freeze one Track 2a system.**

- Train bge-reranker-base on standard hard negatives (Arm A) for folds 1–4 (fold 0 already exists). Use the same settings as the probe.
- Score it out of fold, fused with the frozen first stage by equal-weight RRF.
- Pre-register the fusion rule, and compare against the domain-aware first stage before running.

| Item | Detail |
|---|---|
| Kaggle cost | 4 units × about 30 min on 2 T4s ≈ **1 GPU hour**. Phase 1B used 0.56 of its 10-hour budget |
| Code | none new: `configs/phase1b_probe_units.json` with `--fold 1..4`, then `scripts/p1b_analyze.py` |
| Decision | if the five-fold fused gain over the first stage has an interval above zero, freeze that system for one dev look. That look must be labelled as the second view of dev; Phase 1A was the first |
| Owner approval needed for | the Kaggle run and the later dev look |

## Why this action and not another

- **It is the largest measured lever.** Fold-0 fusion gave +0.10 [+0.071, +0.135], about four times the domain-aware gain (+0.028). It needs one cheap run to move from a one-fold diagnostic to five-fold evidence.
- **It does not reopen the falsified or untestable research claims.** It produces the strongest defensible Track 2 system for the shared-task paper and leaves the remaining days for the BLP project.

## Not recommended now

| Option | Why not |
|---|---|
| A/B/C negative typing on a fused system | a new hypothesis that needs new pre-registration; the ceiling (≤ about 0.025) is too small for the time left |
| Longer-context reranking (e.g. bge-reranker-v2-m3 at 1–2k tokens) to fix the older-turn deficit | measured cost about 40 pairs/s at 512 tokens on a T4; full Track 2 training would far exceed the budget |
| Further seeds or hyperparameter search | nothing to seed: the primary experiment did not run |
