# Phase 1B recommendation

**Run one experiment: does the type of a hard negative matter once its rank is held constant?** It tests TRACE's central claim directly and can fail.

## Why the planned pilot should change

The proposal's DG-2 pilot compares typed negatives with standard hard negatives on two folds and asks for a gain of at least 0.01 nDCG@10 with a confidence interval above zero. It has two problems.

1. **It cannot detect the effect it asks for.** On two folds, 95% intervals between real system pairs extend 0.011 to 0.031 either side of the estimate (`results/phase1a/dg2_power.json`). A true gain of 0.01 would usually be reported as a failure.
2. **It cannot say why typed negatives win.** Typed negatives also sit at different ranks from standard ones. In our oracle test, most of the apparent value of each type disappeared once rank was matched.

## Design

| Item | Choice |
|---|---|
| Sub-track | 2a, where the rank-matched excess is largest |
| Data | Train only, all five grouped folds, out-of-fold scoring |
| Arm A | Standard hard negatives |
| Arm B | Typed mixture (near-miss, context, sibling, standard) |
| Arm C | Untyped negatives drawn to match arm B's rank profile |
| Held constant | Candidates, backbone, seven negatives per positive, steps, learning rate, seed |
| Primary test | B minus C, paired bootstrap clustered by conversation |
| Secondary tests | B minus A and C minus A, with Holm correction |

**Precondition.** Arm A must beat the frozen first stage out of fold (train 0.4787). If it does not, a trained reranker is not yet useful on Track 2. Fix its input first, before asking whether negative type matters. The zero-shot reranker fell to 0.313 on train, and it truncates query, history and passage together at 512 tokens.

**Backbone and cost.** Use the backbone with the lowest measured cost per training step that beats the first stage zero-shot or after one fold of training. Measure cost on Kaggle with a one-fold probe before committing to five folds. All training runs on Kaggle, not on the Mac.

Arm C is the new part and needs a small change to `scripts/train_reranker.py`. The negatives must also be mined again, because the existing file was built with the uncorrected conversation history.

## Decision rule, fixed in advance

| Outcome of B minus C | Action |
|---|---|
| Interval above zero | Type carries information beyond rank. Continue TRACE on Track 2 and add two more seeds |
| Interval includes zero, upper end below 0.01 | Drop typed negatives as the contribution |
| Interval includes zero, upper end 0.01 or more | Inconclusive. Add seeds once, then decide |

A cheaper standard fix runs alongside but makes no research claim: domain-aware fusion weights for Track 2, chosen by grouped CV on train. The train split already shows BGE trailing BM25 by up to 0.20 in BRIGHT-derived domains.

Temporal typing is left out. Removing every explicit-year violation with perfect knowledge gains no more than removing random documents of the same rank.
