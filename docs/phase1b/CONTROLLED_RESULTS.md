# Phase 1B controlled results

All results are on the **train split**, scored out of fold. Dev was not opened in Phase 1B, and the hidden test set was not used.

## 1. Precondition gate (pre-registered; fold 0, 444 topics, 10 domains)

The baseline is the frozen first stage, full depth, out of fold, on the same 444 topics: nDCG@10 0.4868, MRR 0.5059, R@10 0.6485. Every reranker reorders the first stage's top 100, so R@100 is 0.9021 for all of them.

| Unit | nDCG@10 | MRR | R@10 | Δ nDCG@10 vs first stage [95% CI] | p |
|---|---:|---:|---:|---|---:|
| **MiniLM-L6, Arm A, budgeted input (gate unit)** | 0.4545 | 0.4703 | 0.6168 | **−0.032 [−0.082, +0.024]** | 0.29 |
| bge-reranker-base, Arm A, budgeted input (the pre-registered correction) | 0.4597 | 0.4766 | 0.6277 | −0.027 [−0.076, +0.029] | 0.44 |
| MiniLM-L6, Arm A, Phase 1A input | 0.4619 | 0.4755 | 0.6215 | −0.025 [−0.077, +0.032] | 0.43 |
| MiniLM-L6, zero-shot, budgeted input | 0.3155 | 0.3478 | 0.4375 | −0.171 [−0.216, −0.121] | <0.001 |
| MiniLM-L6, zero-shot, Phase 1A input | 0.3159 | 0.3562 | 0.4315 | −0.171 [−0.214, −0.122] | <0.001 |
| bge-reranker-base, zero-shot | 0.1893 | 0.2154 | 0.2941 | −0.298 [−0.348, −0.239] | <0.001 |

**The gate fails.** It required MiniLM Arm A to beat the first stage. The point estimate is −0.032, and the corrected backbone also stays below the first stage. Under the pre-registered rule, **the five-fold A/B/C experiment was not run**, so the primary B − C contrast was not estimated.

### Diagnostic only, not part of the gate: reranker fused with the first stage (equal-weight RRF)

| Unit | nDCG@10 | Δ vs first stage [95% CI] |
|---|---:|---|
| MiniLM-L6 Arm A + first stage | 0.5553 | +0.068 [+0.040, +0.100] |
| bge-reranker-base Arm A + first stage | 0.5875 | +0.101 [+0.071, +0.135] |
| MiniLM-L6 zero-shot + first stage | 0.4079 | −0.079 |

These comparisons are exploratory: one fold, and the fusion rule was not the pre-registered criterion.

## 2. Diagnosis (fold 0, `results/phase1b/probe_diagnostics.json`)

| Turn | Topics | First stage | MiniLM A | base A | MiniLM A + first stage | base A + first stage |
|---|---:|---:|---:|---:|---:|---:|
| 1 (no history) | 103 | 0.353 | **0.437** | 0.393 | 0.468 | 0.507 |
| 2 | 103 | 0.531 | 0.523 | 0.537 | 0.613 | 0.646 |
| 3 | 103 | 0.532 | 0.469 | 0.487 | 0.568 | 0.605 |
| 4 | 63 | 0.538 | 0.440 | 0.475 | 0.597 | 0.593 |
| 5+ | 72 | **0.548** | 0.381 | 0.439 | 0.529 | 0.581 |

| Gold relative to earlier turns | Topics | First stage | MiniLM A | base A |
|---|---:|---:|---:|---:|
| First turn | 103 | 0.353 | 0.437 | 0.393 |
| Gold already gold in an earlier turn | 301 | **0.570** | 0.488 | 0.512 |
| Only new gold | 40 | 0.283 | 0.256 | 0.323 |

What the diagnosis shows:

- **Training works.** MiniLM gains +0.14 over zero-shot, and its loss falls from 3.21 to 0.33 (base: 3.68 to 0.07, which also suggests it is beginning to memorize).
- **Capacity is not the cause.** The 4× larger backbone gives no reliable gain.
- **The cut-off last turn is not the cause either.** The Phase 1A input and the budgeted input score alike, even though the Phase 1A input cuts the most recent turn in 45% of topics with history (`results/phase1b/truncation_stats.json`).
- **The deficit is older context.** The reranker beats the first stage on turn 1 and falls further behind at every later turn. The loss sits in topics whose gold was already gold earlier in the conversation, 68% of topics. The first stage reads the whole conversation through BM25 and the dense model. A 512-token cross-encoder must drop older turns (it does so in 45% of topics with history), and those turns are where reused gold was discussed.
- **The two rankers are complementary.** MiniLM beats the first stage on 156 topics and loses on 170. Taking the better of the two for each topic would score 0.606, and plain RRF already reaches 0.555 to 0.588.

## 3. Side experiment: domain-aware fusion for Track 2 (five folds, all 2,113 train topics, standard engineering)

| System (out of fold, train) | nDCG@10 | MRR | R@10 | R@100 |
|---|---:|---:|---:|---:|
| BM25 + history (official baseline method) | 0.4541 | 0.4696 | 0.5909 | 0.8293 |
| Frozen first stage (global weights, full depth) | 0.4809 | 0.4949 | 0.6392 | 0.9050 |
| **Domain-aware fusion** | **0.5091** | **0.5261** | **0.6604** | 0.8974 |

| Comparison | Δ nDCG@10 [95% CI] | p | Holm |
|---|---|---:|---|
| Domain-aware vs first stage | +0.028 [+0.018, +0.039] | <0.001 | significant |
| Domain-aware vs BM25 + history | +0.055 [+0.041, +0.068] | <0.001 | significant |

- **Shrinkage chosen by nested CV:** n0 = 30 in three folds, 100 in one and 0 in one.
- **Per-domain (exploratory):** the largest gains over the global first stage are medical sciences (+0.083), earth science (+0.079), biology (+0.070), robotics (+0.048) and law (+0.034). Hardware loses −0.026.
- **Caution.** In Phase 1A the global first stage also beat BM25 + history on train (+0.027) but not on dev (−0.015, not significant). Train-fold gains for Track 2 have not transferred reliably to dev, so this result is not a dev claim.

## 4. Not executed

- Five-fold training of arms A, B and C, and therefore the B − C, B − A and C − A tests (gate failed).
- Additional seeds.
- Any dev evaluation.
