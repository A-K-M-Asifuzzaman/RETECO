# Phase 1B statistical analysis

## Methods (fixed in `TRAINING_IMPLEMENTATION.md` before any GPU run)

- **Unit:** a Track 2a train topic, keyed by (domain, topic) because Track 2 topic IDs collide across domains.
- **Aggregation:** per-topic pytrec_eval scores, averaged within each domain, then across domains, matching the official metric. Fold scores are pooled at the topic level, never averaged as per-fold macros.
- **Tests:** paired bootstrap, stratified by domain and clustered by conversation, with 10,000 resamples and a 95% percentile interval, plus a 10,000-flip sign-randomization p-value (`src/reteco/stats.py`). Holm correction is applied within a family of comparisons.
- **Clusters:** 444 fold-0 topics form 103 conversations. All 2,113 train topics form 496.

## Precondition gate

| Comparison (fold 0) | Δ nDCG@10 | 95% CI | p | Pre-registered outcome |
|---|---:|---|---:|---|
| MiniLM Arm A − first stage | −0.0324 | [−0.0820, +0.0240] | 0.29 | fail (needed Δ > 0) |
| base Arm A − first stage (correction) | −0.0271 | [−0.0762, +0.0289] | 0.44 | fail |

- **What the intervals allow.** Both include zero, so they do not show the reranker is worse. They also rule out a gain larger than about +0.03.
- **Why the gate is still decisive.** It was defined on the point estimate, and a reranker that cannot beat its own candidate list cannot show whether its negatives matter.
- **The fusion results** (+0.068 and +0.101, both intervals above zero) are exploratory. They come from a single fold, and fusion was not the gate's criterion.

## Primary test: B − C

**Not estimated.** The experiment that would produce it was not run (gate failed). None of the three pre-registered decision-rule outcomes is reached. No claim of "no effect" is made: an untested effect is not a null effect.

What the data do say about the hypothesis without training (`NEGATIVE_MATCHING_VALIDATION.md`):

- **Near-miss type is mostly rank.** At matched rank, a type-blind draw already contains 60% near-misses (B has 43%).
- **A contrast would mainly test context and sibling enrichment.** B holds 29% context documents and 9% sibling gold; C holds 10% and 0.2%.
- **Phase 1A's headroom ceiling is small.** With perfect knowledge, removing every context violation gains at most +0.025 over removing random documents of the same rank.

## Side experiment

Two comparisons of domain-aware fusion over all 2,113 topics, Holm-corrected together:

| Comparison | Δ | 95% CI | p | Holm |
|---|---:|---|---:|---|
| vs frozen first stage | +0.0282 | [+0.0180, +0.0387] | <0.001 | reject the null |
| vs BM25 + history | +0.0550 | [+0.0414, +0.0683] | <0.001 | reject the null |

Selection was nested: per-domain weights and the shrinkage n0 were chosen without the held-out fold. These are train-fold estimates only.

## Threats to validity

- **One fold.** The gate rests on 444 topics and 103 conversations.
- **Hyperparameters fixed in advance, not tuned:** learning rate, two epochs, budget split.
- **Fusion weights not tuned.** Equal-weight RRF is a fixed rule.
- **Train–dev transfer for Track 2 is unreliable.** Phase 1A's first stage went from +0.027 on train to −0.015 on dev.
- **Correction to Phase 1A's baseline number:** the applied first stage scores 0.4809 out of fold, not 0.4787. The difference comes from a top-100 shortcut used during weight fitting; both are reproduced by `scripts/p1b_first_stage_oof.py`.
