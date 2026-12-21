# Phase 1D: the single frozen dev evaluation and its resources

**Sequence:**
1. Protocol frozen at `cbd333c`.
2. Model trained once.
3. Model frozen at `a89ebe2` (`FROZEN_MODEL.md`).
4. Dev scored once on Kaggle.
5. Dev evaluated once by `scripts/p1d_dev_eval.py`. The script refuses to run again because `results/phase1d/dev_eval.json` now exists.

This is the **second** documented dev evaluation (Phase 1A was the first). It is not a hidden-test score.

## Outcome

| System | nDCG@10 (official) |
|---|---:|
| A: official BM25 + history | 0.4379 |
| B: frozen first stage | 0.4228 |
| D: final reranker alone | 0.4657 |
| **E: B + D, RRF** | **0.5514** |

| Test | Δ [95% CI] | p |
|---|---|---:|
| E − A (primary) | +0.1135 [+0.0845, +0.1411] | 0.0001 |
| E − B (secondary) | +0.1286 [+0.1073, +0.1498] | 0.0001 |

**Frozen rule:** E beats both baselines. The gains are recorded, and E is the leading dev-evaluated Track 2a system. No novelty claim. No further dev evaluation.

**Details and sources:**
- per-turn, per-evidence, per-domain results and latency: `instructor_handoff/RETECO/BASELINE_VS_FINAL_RESULTS.md`;
- raw results: `results/phase1d/dev_eval.json`;
- scored runs: `results/phase1d/dev_runs/` (git-ignored; rebuildable by re-running the Kaggle job);
- registry rows: `P1D-T2A-FINAL-DEV` and `P1D-T2A-RERANK-DEV`.

## Kaggle resources

| Job | Notebook | Code | Wall time | GPU hours | Quota after |
|---|---|---|---:|---:|---:|
| Full-train reranker | `reteco-p1d-train` v1 | `cbd333c` | 1,899 s | 0.53 | 5.34 h |
| Dev scoring | `reteco-p1d-dev` v1 | `a89ebe2` | 480 s | 0.14 | 5.48 h |
| **Phase 1D total** | | | | **0.67 of 1.5 approved** | |

- **Weekly quota:** 30 h, which resets on 26 December 2026.
- **Hardware:** 2× Tesla T4; the training run used one.
- **Peak memory:** 7,810 MiB in training, about 2.3 GB per GPU in scoring.
- **Not used:** no OpenAI API, no hidden test, no BLP, no merges.
