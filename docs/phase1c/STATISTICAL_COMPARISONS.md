# Phase 1C statistical comparisons

## Method (frozen in `INDEPENDENT_VALIDATION.md`)

- **Metric:** domain-macro nDCG@10 over pooled per-topic scores.
- **Uncertainty:** paired bootstrap stratified by domain and clustered by conversation, 10,000 resamples, 95% percentile interval, plus a sign-flip randomization p-value with 10,000 flips. Each comparison uses identical topics.
- **Correction:** the primary comparison (E − C) is not corrected. The five secondary comparisons are Holm-corrected as one family. The smallest p-value attainable with 10,000 flips is about 0.0001.

## Primary population: folds 1–4 (1,669 topics, 393 conversations)

| Comparison | Δ nDCG@10 | 95% CI | Relative | p | Holm | Δ MRR | Δ R@10 | Δ R@100 |
|---|---:|---|---:|---:|---|---:|---:|---:|
| **E − C (primary)** | **+0.0549** | **[+0.0361, +0.0738]** | +10.7% | <0.001 | n/a | +0.054 | +0.059 | +0.003 |
| E − B | +0.0872 | [+0.0687, +0.1052] | +18.2% | <0.001 | significant | +0.092 | +0.086 | 0 |
| E − A | +0.1056 | [+0.0835, +0.1278] | +22.9% | <0.001 | significant | +0.108 | +0.129 | +0.071 |
| D − B | −0.0324 | [−0.0624, −0.0020] | −6.8% | 0.054 | not significant | −0.034 | −0.019 | 0 |
| D − C | −0.0647 | [−0.0934, −0.0362] | −12.7% | <0.001 | significant | −0.072 | −0.046 | +0.003 |
| C − B | +0.0323 | [+0.0207, +0.0437] | +6.7% | <0.001 | significant | +0.038 | +0.027 | −0.003 |

**Gate: PASS.** The E − C interval lies entirely above zero. E − B is significant after correction, independently of the domain-aware baseline.

## All five folds (descriptive; 2,113 topics, 496 conversations)

| Comparison | Δ nDCG@10 | 95% CI | Relative | p | Holm |
|---|---:|---|---:|---:|---|
| E − C | +0.0617 | [+0.0448, +0.0779] | +12.1% | <0.001 | n/a |
| E − B | +0.0899 | [+0.0735, +0.1056] | +18.7% | <0.001 | significant |
| E − A | +0.1167 | [+0.0971, +0.1358] | +25.7% | <0.001 | significant |
| D − B | −0.0311 | [−0.0579, −0.0045] | −6.5% | 0.035 | significant |
| D − C | −0.0593 | [−0.0851, −0.0340] | −11.6% | <0.001 | significant |
| C − B | +0.0282 | [+0.0182, +0.0385] | +5.9% | <0.001 | significant |

## Reading the numbers

- **Smaller than the hypothesis-generating fold.** The confirmatory E − C (+0.055) is below fold 0's +0.085, and E − B is +0.087 against fold 0's +0.101. That shrinkage is expected when a hypothesis is chosen on one fold. The gain still survives on four untouched folds with a clearly positive interval.
- **Consistent across folds.** E − C is positive in every held-out fold (+0.027 to +0.086).
- **Not uniform across subgroups.** The gain is concentrated in first turns, new-evidence turns and StackExchange-style domains. E trails C in four BRIGHT-derived domains. Subgroup intervals are exploratory and uncorrected.

## Limits

- **Train split only.** In Phase 1A, a Track 2a gain on train (first stage over BM25 + history, +0.027) did not transfer to dev (−0.015, not significant). Dev transfer of E is untested.
- **One seed per fold, one fixed fusion rule, no tuning.** The result says nothing about whether other weights would do better.
- **The fold-0 checkpoint was not saved in Phase 1B.** Its scores are kept; the model can be retrained from the pinned checkpoint and seed.
