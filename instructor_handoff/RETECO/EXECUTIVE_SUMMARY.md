# RETECO: executive summary

**Project:** SemEval-2027 Task 1 (RETECO), evidence retrieval for temporal questions (Track 1) and multi-turn conversations (Track 2a), and grounded answers (2b, 2c). This handoff is dated 30 December 2026.

**Caveats for every number below:**
- All are **development-set** or **train out-of-fold** results; no hidden-test result exists.
- Generation scores (2b, 2c) are **proxy scores** from open judge models and an NLI model. They are not official scores, and no person has checked the answers.
- The development set was looked at twice: once in Phase 1A for all subtracks, and once in Phase 1D for Track 2a.

## Results

| Subtrack | Official BM25 baseline (dev) | Our system (dev) | Gain [95% CI] |
|---|---:|---:|---|
| 1a | 0.1147 | **0.2937** | +0.179 [+0.143, +0.215] |
| 1b | 0.1177 | **0.3067** | +0.189 [+0.151, +0.226] |
| 2a | 0.4379 (with history) | **0.5514** | **+0.114 [+0.085, +0.141]** |

The Track 2a system had a train out-of-fold score of **0.5708** across five folds; that estimate is kept separate from the dev number. Evidence for every number is in `BASELINE_VS_FINAL_RESULTS.md`.

**Answer generation (train folds only)**

| Study | Result | Strength of evidence |
|---|---|---|
| 2b: which open model to use, with gold passages (1,669 turns) | Granite-4.2-8B first on both judges: J1 0.905 against 0.871 and 0.866; J2 0.846 against 0.816 and 0.815 | preregistered comparison, proxy judges; its faithfulness against Qwen3.5-9B is disputed |
| 2c pilot: what imperfect retrieval costs (120 turns) | sentences without gold support rise from 31% to 53%; from 40% to 74% when no gold passage was retrieved | one fold, compared after the pilot was read |
| 2c pilot: does an abstention instruction help? | judges score it 0.08 and 0.10 lower; it hedges in 76% of answers even with all gold passages present | pilot, 40 judged turns; no adoption decision |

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
6. **Generation depends on retrieval.** System E's top five hold every gold passage for 49% of turns and none for 25%. Unsupported content is highest where none was retrieved.
7. **Negative results, reported as such:**
   - Training against temporally typed negatives (the temporal half of the initial TRACE idea) was falsified: removing such documents with perfect knowledge would gain nothing.
   - A typed hard-negative hypothesis was never tested, because its precondition failed. No claim is made either way.
   - An instruction to abstain made the generator hedge instead of declining selectively.

## Status

| Item | Status |
|---|---|
| Final models | Frozen. Track 2a checkpoint SHA-256 `95945928…141c` is stored outside git, on the local SSD. |
| Submission pipeline | Exact commands documented (`DEMO_GUIDE.md`). |
| Paper | Instructor-review version in the official ACL format: `RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf` (8 pages; body on pages 1–5). The earlier manuscript's typed-constraint framing contradicts the evidence (`PAPER_READINESS.md`). |
| Slides | `RETECO_Instructor_Presentation.pdf` (17 slides). |
| Generation | Generator selected. The larger 2c study (folds 1–4) has not started: gate G4 needs a human reading of 120 answers. |
| Compute | About 57 Kaggle GPU session hours for the whole project: 25.4 encoding (September), 5.5 retrieval, 25.2 generator selection, 1.3 pilot. No paid API. |

## External dependency

System E needs each turn's conversation history. The official task page lists the dialogue history as an input for Track 2. The test file itself has not been released, so the exact field is still to be checked.

## January

The evaluation opens on 10 January 2027. Once the test data is released:
1. Run the frozen pipelines, with no retuning.
2. Validate the run format.
3. Submit.
4. Insert the test scores into the paper.
