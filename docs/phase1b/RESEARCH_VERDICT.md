# Phase 1B research verdict

## Hypothesis

Training a Track 2a reranker on hard negatives chosen by constraint type (near-miss, context, sibling) improves ranking beyond equally difficult, rank-matched negatives. The primary test was B − C.

## Verdict: inconclusive. Not tested, because its precondition failed.

**What was required.** The pre-registered precondition was that a reranker trained on standard hard negatives (Arm A) beats the frozen first stage out of fold on one fold before any typed-negative comparison is run. It did not:

- MiniLM-L6: −0.032 [−0.082, +0.024].
- bge-reranker-base, the pre-registered correction: −0.027 [−0.076, +0.029].

A reranker that cannot improve on its own candidate list gives no meaningful test of which negatives it should learn from. So the A/B/C experiment was not run. This is not evidence that typed negatives have no effect.

## What Phase 1B established (measured, train split)

1. **The Phase 1A input cut the conversation's most recent turn in 45% of topics with history.** The budgeted input fixes this, with tests, but the fix does not change trained-reranker accuracy: 0.4545 against 0.4619 on fold 0.
2. **Training helps a lot; reranking alone still does not beat the hybrid first stage on Track 2.**
   - Training: zero-shot 0.316 → trained 0.455.
   - Where the reranker wins: first turns (+0.084).
   - Where it loses: later turns, by up to −0.17. The loss sits in the 68% of topics whose gold was already gold earlier in the conversation.
   - Why: the first stage reads the whole conversation; a 512-token cross-encoder cannot.
3. **The reranker and the first stage are complementary.** Equal-weight fusion gains +0.068 (MiniLM) and +0.101 (base) on fold 0, both intervals above zero (exploratory).
4. **Near-miss type is mostly a proxy for rank.** At matched rank, 60% of type-blind negatives are near-misses anyway. Together with Phase 1A's rank-matched headroom ceiling (at most about +0.025, even for a perfect constraint oracle), the remaining room for a type effect on Track 2 is small.
5. **Domain-aware fusion is a confirmed train-fold gain:** +0.028 [+0.018, +0.039] over the first stage across all five folds. It is standard engineering, has not been checked on dev, and Track 2 train gains have not transferred to dev before.

## Consequence for TRACE

- **Temporal typing:** falsified in Phase 1A. It was not reopened.
- **Context and sibling typing:** untested. Its upper bound is small, and it would need a reranker that first beats the first stage, which in turn needs more conversation context than 512 tokens or fusion with the first stage. Neither fits the time left before the deadline as a research contribution.
- **Recommendation:** stop treating typed negatives as the paper's contribution. This is a judgment from the evidence above, not an outcome of the B − C decision rule.

## What can be claimed in the paper

- **Supported:**
  - reproduced baselines;
  - the history-truncation finding and its fix;
  - the per-turn complementarity finding (fold 0, exploratory);
  - near-miss type ≈ rank;
  - the rank-matched negative control as a method;
  - the first stage and the domain-aware fusion on train;
  - the Phase 1A dev results.
- **Not supported:** any claim that constraint-typed negatives improve retrieval.
