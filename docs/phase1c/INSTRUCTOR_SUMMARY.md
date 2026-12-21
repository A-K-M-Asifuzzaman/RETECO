# RETECO (SemEval-2027 Task 1): what is established, as of 21 December 2026

Retrieval for time-sensitive (Track 1) and multi-turn conversational (Track 2) questions. Metric: official domain-macro nDCG@10.

## Results

| Track | Official BM25 | Our best system | Where measured |
|---|---:|---:|---|
| 1a, temporal QA | 0.1147 | **0.2937** (hybrid BM25 + dense + zero-shot reranker) | dev, scored once with a frozen configuration |
| 1b, temporal steps | 0.1177 | **0.3067** | dev, scored once |
| 2a, conversational | 0.4379 (with history) | **0.5708** train out of fold, vs 0.4541 for BM25 + history on the same topics | train, five folds; not yet on dev |

## How the evidence was produced

- **Exact baselines.** The official BM25 baselines were reproduced from raw data with zero difference.
- **No selection on evaluation data.** Every model choice was made by grouped five-fold cross-validation on train. Dev was opened once per frozen configuration; the hidden test set was never used.
- **Uncertainty.** Paired bootstrap clustered by conversation and stratified by domain, with Holm correction.
- **Compute and records.** All GPU work in Phases 1A–1C ran on Kaggle (4.81 GPU hours). Every number traces to a run file, a metrics JSON and a registry entry.

## Research findings

1. **The original TRACE hypothesis was tested and mostly rejected.**
   - **Temporal typing:** temporal constraint violations explain no ranking loss beyond rank itself. Removing every explicit-year violation with perfect knowledge gains no more than removing random documents at the same rank.
   - **Near-miss type:** it is mostly a proxy for rank. A rank-matched random draw is already 60% "near-misses".
   - **Typed negatives:** the precondition for testing them failed, so that experiment was not run.
2. **A preprocessing bug was found and fixed.** The Phase 1A reranker input silently cut the most recent conversation turn in 45% of multi-turn topics.
3. **The confirmed Track 2 result is complementarity.**
   - A cross-encoder trained on our data is worse than the conversation-history first stage on its own (−0.032).
   - Fused with it, the pair is clearly better: +0.087 over the first stage and +0.055 over the best fusion baseline, confirmed on four folds held out after the idea was formed.
   - The reranker helps most on first turns and on new evidence. The first stage protects turns whose answer reuses earlier evidence, which the 512-token reranker cannot see.

## Open items

- Track 2a still needs one approved dev evaluation.
- Two questions are pending with the organizers, including whether test turns include conversation history.
- Novelty has not been checked against the literature. The contribution is presented as careful engineering plus analysis, not a new method.
