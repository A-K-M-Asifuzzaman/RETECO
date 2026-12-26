# Statistical validation

## Method (`src/reteco/stats.py`, tested by `tests/test_stats.py`)

- **Pairing.** Both systems are scored on the same topics, qrels and corpus.
- **Statistic.** The difference in domain-macro nDCG@10: per-topic scores are averaged within each domain, then across domains, as in the official metric.
- **Confidence interval.** Paired bootstrap, 10,000 resamples:
  - stratified by domain;
  - resampling whole conversations (Track 2) or question groups (Track 1), so dependent turns move together.
- **p-value.** Sign-flip randomization at the cluster level, 10,000 permutations.
- **Multiplicity.** Holm correction within each pre-declared family. Subgroup intervals (domain, turn, evidence type) are exploratory and uncorrected.
- **Rationale.** Paired, resampling-based tests follow IR practice (`smucker2007a`, `urbano2019statistical`, `sakai2014statistical`). Clustering by conversation is needed because turns of one conversation are not independent.

## Phase 1A, dev, all subtracks (first dev look)

Source: `results/phase1a/cmp_dev/*.json`, Holm family `holm.json`.

| Comparison | Δ nDCG@10 [95% CI] | p | Holm reject |
|---|---|---:|:---:|
| 1a final − BM25 | +0.179 [+0.143, +0.215] | 0.0001 | yes |
| 1b final − BM25 | +0.189 [+0.151, +0.226] | 0.0001 | yes |
| 1a final − first stage | +0.019 [+0.005, +0.035] | 0.011 | no |
| 1b final − first stage | +0.002 [−0.014, +0.016] | 0.84 | no |
| 2a first stage − BM25 + history | −0.015 [−0.042, +0.010] | 0.28 | no |

## Phase 1B, train fold 0 (precondition gate; exploratory fusion)

Source: `results/phase1b/probe_results.json`.

| Comparison | Δ [95% CI] | p |
|---|---|---:|
| bge-reranker-base fine-tuned − first stage (**gate**) | −0.027 [−0.076, +0.029] | 0.44 |
| MiniLM fine-tuned − first stage (**gate**) | −0.032 [−0.082, +0.024] | 0.29 |
| fused (bge-base) − first stage (exploratory) | +0.101 [+0.071, +0.135] | — |

Gate rule: the reranker must beat the first stage. It failed, so the pre-registered A/B/C experiment was not run.

## Phase 1C, train folds 1–4 (confirmatory; plan frozen at commit `f6200db`)

1,669 topics, 393 conversations. Source: `results/phase1c/fusion_validation.json`, `primary_confirmatory.tests`.

| Comparison | Δ [95% CI] | p | Role |
|---|---|---:|---|
| **E − C** (fusion vs domain-aware fusion) | **+0.055 [+0.036, +0.074]** | 0.0001 | primary gate: **PASS** |
| E − B | +0.087 [+0.069, +0.105] | 0.0001 | secondary, Holm reject |
| E − A | +0.106 [+0.083, +0.128] | 0.0001 | secondary, Holm reject |
| D − B | −0.032 [−0.062, −0.002] | 0.054 | secondary, not rejected |
| D − C | −0.065 [−0.093, −0.036] | 0.0001 | secondary, Holm reject |
| C − B | +0.032 [+0.021, +0.044] | 0.0001 | secondary, Holm reject |

**Consistency.** E − C is positive in each of the five folds (+0.027 to +0.086). Fold 0 is exploratory; it suggested the hypothesis.

## Phase 1D, dev (second and final dev look; Track 2a only)

- **Frozen and run once:** the plan was frozen at commit `cbd333c` and the model at commit `a89ebe2`; the evaluation ran once.
- **Data:** 858 topics, 211 conversations.
- **Source:** `results/phase1d/dev_eval.json`.

| Comparison | Δ nDCG@10 [95% CI] | p | Role |
|---|---|---:|---|
| **E − A** (vs official BM25 + history) | **+0.1135 [+0.0845, +0.1411]** | 0.0001 | primary |
| E − B (vs frozen first stage) | +0.1286 [+0.1073, +0.1498] | 0.0001 | secondary |

- **Multiplicity:** both tests reject at α = 0.05, including after Holm correction over the two (p = 0.0001 each).
- **Subgroups:** per-turn, per-evidence and per-domain intervals (2,000 resamples) are exploratory and are in `BASELINE_VS_FINAL_RESULTS.md`.

**Caveats:**
- This is the second dev look. The first, in Phase 1A, showed that the Track 2a first stage did not beat BM25 + history.
- E's design was fixed on train folds before this evaluation (`docs/phase1d/FINAL_PROTOCOL.md`), but dev is not an untouched holdout.
- It is not a hidden-test result.

## Phase 2B, train folds 1–4: generator selection (preregistered)

1,669 turns, 393 conversations, gold passages, proxy judges. Bootstrap by conversation, stratified by domain, 10,000 resamples; Holm over the three pairs. Source: `results/phase2b/analysis/select_S_sensitivity.json`.

| Comparison | J1 difference [95% CI] | J2 difference [95% CI], least favourable completion | Holm p |
|---|---|---|---:|
| Granite-4.2-8B − Qwen3.5-9B | +0.035 [+0.024, +0.046] | +0.030 [+0.023, +0.037] | 0.0003 |
| Granite-4.2-8B − Qwen3.5-4B | +0.039 [+0.028, +0.049] | +0.031 [+0.023, +0.038] | 0.0003 |

Three J2 scores were invalid, one per model. The registered selection refused to run on incomplete scores, so a dated amendment tested every possible value: Granite is selected in 125 of 125 cases.

## Phase 2C pilot, train fold 0 (descriptive, uncorrected)

120 turns, 40 judged. Bootstrap by conversation, 2,000 resamples. The pilot makes no decision between the two prompts.

| Comparison | Measure | Difference [95% CI] | Status |
|---|---|---|---|
| BA − B | J1 mean score | −0.081 [−0.141, −0.024] | registered pilot table |
| BA − B | J2 mean score | −0.100 [−0.140, −0.058] | registered pilot table |
| BA − B, no gold retrieved | unsupported by gold, original protocol | −0.103 [−0.178, −0.021] | registered pilot table |
| BA − B, no gold retrieved | the same, Amendment 1 | −0.096 [−0.170, −0.017] | amendment fixed before the run |
| BA − B, no gold retrieved | the same, all hedging left out | −0.043 [−0.131, +0.041] | post hoc |
| B − gold passages, all turns | unsupported by gold | +0.221 [+0.171, +0.276] | post hoc |
| B − gold passages, no gold retrieved | unsupported by gold | +0.340 [+0.237, +0.444] | post hoc |
| No gold − all gold, BA abstention rate, strict list | gate G4 | +0.090 [−0.077, +0.245] | automated stand-in; gate unresolved |
