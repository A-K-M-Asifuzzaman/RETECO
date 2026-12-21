# RETECO: executive summary

**Project:** SemEval-2027 Task 1 (RETECO), evidence retrieval for temporal questions (Track 1) and multi-turn conversations (Track 2a). This handoff is dated 21 December 2026.

**Caveats for every number below:**
- All are **development-set** or **train out-of-fold** results; no hidden-test result exists.
- The development set was looked at twice: once in Phase 1A for all subtracks, and once in Phase 1D for Track 2a.

## Results

| Subtrack | Official BM25 baseline (dev) | Our system (dev) | Gain [95% CI] |
|---|---:|---:|---|
| 1a | 0.1147 | **0.2937** | +0.179 [+0.143, +0.215] |
| 1b | 0.1177 | **0.3067** | +0.189 [+0.151, +0.226] |
| 2a | 0.4379 (with history) | **0.5514** | **+0.114 [+0.085, +0.141]** |

The Track 2a system had a train out-of-fold score of **0.5708** across five folds; that estimate is kept separate from the dev number. Evidence for every number is in `BASELINE_VS_FINAL_RESULTS.md`.

## What the systems are

- **Track 1:** BM25 plus a dense retriever (bge-base), fused by reciprocal rank fusion (RRF), with a light zero-shot reranker. Weights were chosen on train.
- **Track 2a (system E):**
  - First stage: a history-aware hybrid of BM25 and bge-base.
  - Reranker: bge-reranker-base, fine-tuned once on all train data.
  - Fusion: the reranked list is fused **back** with the first-stage ranking by equal-weight RRF.

All of these are standard components. This is a **system-description** contribution, not a new method.

## What we learned

1. **Baselines.** The official BM25 baselines reproduce exactly.
2. **Track 1.** Hybrid retrieval more than doubles BM25 on dev.
3. **Weak reranker, strong fusion (train).** Out of fold, the fine-tuned reranker is *weaker* than its first stage on its own (−0.032). Fused with it, it adds +0.087. This was confirmed on four held-out folds under a pre-registered plan.
4. **Dev transfer.** On dev, the frozen fused system scores within 0.015 of its out-of-fold estimate on folds 1–4 (0.5514 vs 0.5658). It beats BM25 + history by +0.114 and its own first stage by +0.129, both with p = 0.0001.
   - It wins at every turn depth and in 9 of 11 domains.
   - It trails BM25 + history in two BRIGHT-derived domains: psychology (−0.052) and earth_science (−0.013).
5. **Ranking, not recall.**
   - The remaining Track 2a error is mostly ordering within the first stage's top 100.
   - Recall@100 is about 0.91; a perfect re-ordering of the top 100 would reach 0.92 nDCG@10 on train.
6. **Negative results, reported as such:**
   - Training against temporally typed negatives (the temporal half of the initial TRACE idea) was falsified: removing such documents with perfect knowledge would gain nothing.
   - A typed hard-negative hypothesis was never tested, because its precondition failed. No claim is made either way.

## Status

| Item | Status |
|---|---|
| Final models | Frozen. Track 2a checkpoint SHA-256 `95945928…141c` is stored outside git, on the local SSD and in the Kaggle output. |
| Submission pipeline | Exact commands documented (`DEMO_GUIDE.md`). |
| Paper | Instructor-review version in the official ACL format: `RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf` (6 pages; body on pages 1–4). The earlier manuscript's typed-constraint framing contradicts the evidence (`PAPER_READINESS.md`). |
| Slides | `RETECO_Instructor_Presentation.pdf` (14 slides). |
| Compute | All GPU work on Kaggle: 5.48 GPU hours in total across all phases. Phase 1D used 0.67 of its 1.5 h budget. No OpenAI spend. |

## External blocker

The organizers must confirm that the **test release includes each turn's `conversation_history`**. System E depends on it, and no validated Track 2a system exists without it.

## January

Once the test data is released:
1. Run the frozen pipelines, with no retuning.
2. Validate the run format.
3. Submit.
4. Insert the test scores into the paper.
