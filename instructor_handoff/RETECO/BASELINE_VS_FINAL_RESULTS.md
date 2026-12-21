# Baseline vs final results

Every number links to its evidence.

**Read every table with these caveats:**
- All numbers are **development-set** or **train out-of-fold** results.
- **None is a hidden-test score.**
- The development set has been looked at twice: in Phase 1A for all subtracks, and in Phase 1D for Track 2a system E.

## Final scores, all subtracks (dev, nDCG@10, official scorer)

| Subtrack | Official BM25 baseline | Final system | Δ [95% CI] | Evidence |
|---|---:|---:|---|---|
| 1a | 0.1147 | **0.2937** | +0.179 [+0.143, +0.215] | `P1A-T1A-FINAL`; `results/phase1a/cmp_dev/1a_final_vs_bm25.json`; re-scored in `results/phase1d/track1_repro.json` |
| 1b | 0.1177 | **0.3067** | +0.189 [+0.151, +0.226] | `P1A-T1B-FINAL`; `results/phase1a/cmp_dev/1b_final_vs_bm25.json`; `results/phase1d/track1_repro.json` |
| 2a | 0.4379 (with history) | **0.5514** | **+0.1135 [+0.0845, +0.1411]** | `P1D-T2A-FINAL-DEV`; `results/phase1d/dev_eval.json` |

Track 2a, train out of fold (kept separate from dev): **0.5708**, all five folds (`P1C-T2A-FUSION-OOF`, `results/phase1c/fusion_validation.json`).

## Track 2a: the single frozen dev evaluation (Phase 1D)

- **Run:** `scripts/p1d_dev_eval.py`, run once at commit `a89ebe2`.
- **Model:** SHA-256 `95945928…141c`.
- **Data:** 858 topics, 211 conversations.
- **Scoring:** official numbers come from the organizers' `score_runs.py`.
- **Exact runs scored:** `results/phase1d/dev_runs/<system>/`.

| System | nDCG@10 | MRR | R@10 | R@100 |
|---|---:|---:|---:|---:|
| A: official BM25 + conversation history | 0.4379 | 0.4620 | 0.5631 | 0.8217 |
| B: frozen Phase 1A first stage | 0.4228 | 0.4296 | 0.5834 | 0.9092 |
| D: final reranker alone (descriptive) | 0.4657 | 0.4755 | 0.6466 | 0.9092 |
| **E: B + D, equal-weight RRF** | **0.5514** | **0.5610** | **0.7194** | 0.9092 |

| Test | Δ nDCG@10 | 95% CI | p (randomization) | Relative |
|---|---:|---|---:|---:|
| **E − A (primary)** | **+0.1135** | [+0.0845, +0.1411] | 0.0001 | +25.9% |
| E − B (secondary) | +0.1286 | [+0.1073, +0.1498] | 0.0001 | +30.4% |

- **Statistics:** paired bootstrap, 10,000 resamples, stratified by domain and resampling whole conversations. The p-value is the smallest attainable with 10,000 permutations.
- **Other metrics:**

| Comparison | MRR | R@10 | R@100 |
|---|---:|---:|---:|
| E − A | +0.099 | +0.156 | +0.087 (from the first stage's deeper recall) |
| E − B | +0.131 | +0.136 | 0.000 |

### Outcome under the frozen rule (`docs/phase1d/FINAL_PROTOCOL.md`)

E beats both BM25 + history and the first stage. So:
- the gains above are recorded;
- E is the **leading development-evaluated Track 2a system**.

No novelty is claimed. Dev will not be evaluated again.

### Per turn (exploratory; 2,000 resamples, uncorrected)

| Turn | n | A | B | D | E | E − A [95% CI] | E − B [95% CI] |
|---|---:|---:|---:|---:|---:|---|---|
| 1 | 211 | 0.261 | 0.319 | 0.385 | 0.466 | +0.205 [+0.168, +0.243] | +0.147 [+0.118, +0.178] |
| 2 | 211 | 0.497 | 0.438 | 0.511 | 0.554 | +0.056 [+0.015, +0.099] | +0.116 [+0.085, +0.145] |
| 3 | 211 | 0.508 | 0.468 | 0.474 | 0.589 | +0.081 [+0.039, +0.121] | +0.121 [+0.086, +0.158] |
| 4 | 121 | 0.502 | 0.500 | 0.506 | 0.650 | +0.148 [+0.089, +0.205] | +0.150 [+0.110, +0.191] |
| 5+ | 104 | 0.435 | 0.440 | 0.463 | 0.562 | +0.127 [+0.064, +0.180] | +0.122 [+0.069, +0.153] |

### By evidence type (exploratory)

| Group | n | A | B | D | E | E − A | E − B |
|---|---:|---:|---:|---:|---:|---|---|
| first turn | 211 | 0.261 | 0.319 | 0.385 | 0.466 | +0.205 [+0.168, +0.243] | +0.147 [+0.118, +0.178] |
| gold reused from earlier turns | 568 | 0.545 | 0.493 | 0.527 | 0.625 | +0.080 [+0.038, +0.115] | +0.132 [+0.106, +0.160] |
| only new gold | 79 | 0.146 | 0.203 | 0.288 | 0.279 | +0.133 [+0.072, +0.187] | +0.076 [+0.033, +0.115] |

### Per domain (exploratory, sorted by E − A)

| Domain | n | A | B | D | E | E − A |
|---|---:|---:|---:|---:|---:|---:|
| politics | 54 | 0.322 | 0.389 | 0.536 | 0.601 | +0.279 |
| medicalsciences | 44 | 0.173 | 0.212 | 0.452 | 0.451 | +0.278 |
| drones | 38 | 0.295 | 0.382 | 0.474 | 0.523 | +0.228 |
| law | 66 | 0.344 | 0.315 | 0.439 | 0.515 | +0.171 |
| hardware | 58 | 0.338 | 0.385 | 0.391 | 0.496 | +0.158 |
| robotics | 75 | 0.512 | 0.442 | 0.445 | 0.594 | +0.082 |
| economics | 92 | 0.474 | 0.453 | 0.361 | 0.537 | +0.063 |
| biology | 115 | 0.607 | 0.512 | 0.645 | 0.658 | +0.051 |
| sustainable_living | 84 | 0.553 | 0.497 | 0.454 | 0.556 | +0.003 |
| earth_science | 133 | 0.626 | 0.528 | 0.480 | 0.614 | −0.013 |
| psychology | 99 | 0.573 | 0.536 | 0.445 | 0.521 | −0.052 |

Source for all three subgroup tables: `results/phase1d/dev_eval.json`.

### Latency and compute

| Item | Value |
|---|---|
| Reranking | 85,800 question–passage pairs, 858 questions × top 100 |
| GPU time | 732 GPU-seconds on two Tesla T4s, about 0.85 s per question per T4, including model loading |
| Kaggle session | 480 s wall, of which 427 s scoring |
| Peak memory | 2,231 / 2,341 MiB per GPU |
| Dev-scoring cost | 0.14 GPU hours (quota 5.34 → 5.48 h) |
| Phase 1D total | **0.67 GPU hours** of the 1.5 h budget (training 0.53 h + dev scoring 0.14 h) |

Sources: `results/phase1d/kaggle_dev/p1d_dev/session_meta.json`, `results/phase1d/dev_eval.json` (`inference`).

## How the dev result compares with the out-of-fold estimate

| | Out of fold, train (Phase 1C, folds 1–4) | Dev (Phase 1D) |
|---|---:|---:|
| A | 0.4602 | 0.4379 |
| B | 0.4786 | 0.4228 |
| D | 0.4463 | 0.4657 |
| E | 0.5658 | 0.5514 |
| E − B | +0.087 [+0.069, +0.105] | +0.129 [+0.107, +0.150] |
| E − A | +0.106 [+0.083, +0.128] | +0.114 [+0.085, +0.141] |

- **E transferred.** Its dev score is within 0.015 of the folds 1–4 out-of-fold estimate.
- **What differs on dev:**
  - The first stage B is weaker on dev, as already seen in Phase 1A.
  - The reranker alone is stronger on dev. It was trained on 25% more data (all folds), and dev differs from train.
  - Neither difference was tested. They are descriptive.
