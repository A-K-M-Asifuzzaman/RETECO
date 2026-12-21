# RETECO (SemEval-2027 Task 1): final progress report

**Author:** A K M Asifuzzaman, East Delta University, Bangladesh. **Date:** 21 December 2026.

This report corrects the Phase 1D report of 21 December 2026:
- the presentation has **14** slides, not 15;
- the manuscript source is `instructor_handoff/RETECO/paper/reteco_system_paper.tex`.

The paper has since been converted to the official ACL format. No experimental result has changed.

**Read every score with these caveats:**
- Each is a development-set or train cross-validation result.
- **No hidden-test result exists.**
- The development set was looked at twice: once in Phase 1A for all subtracks, and once in Phase 1D for Track 2a.

## 1. Code and review history

Each phase was developed on its own research branch and reviewed as a GitHub pull request (#1–#5). All were merged into `main` on 21 December 2026.

Key Phase 1D commits:

| Commit | What it fixed |
|---|---|
| `cbd333c` | protocol frozen before any GPU work |
| `a89ebe2` | model frozen before any dev scoring |
| `70d107b` | the dev evaluation and handoff |

## 2. Compute

- **Where:** all GPU work ran on Kaggle (Tesla T4); none on the local machine's GPU.
- **Total:** 5.48 GPU hours.

| Phase | GPU hours |
|---|---:|
| 1A | 3.05 |
| 1B | 0.56 |
| 1C | 1.20 |
| 1D | 0.67 (budget 1.5) |

- **Paid API use:** none (OpenAI API spend $0).

## 3. Final Track 2a model

**Base model:** `BAAI/bge-reranker-base`, revision `2cfc18c`.

**Training:**
- one positive and 7 hard negatives per group, drawn from the first stage's top 30;
- listwise cross-entropy, 2 epochs (1,074 steps), AdamW with learning rate 2e-5, fp16, seed 20270101;
- all 2,113 train topics (4,296 groups);
- 1,752 s on one T4, peak 7.8 GB.

**Checkpoint:**
- SHA-256 `95945928be2db51f145b10e144758a21b893fc23755f05cd2d03b5405343141c`;
- stored outside git, on the local SSD and in the Kaggle output.

## 4. Freezing before the dev evaluation

At commit `a89ebe2`, before any dev scoring:
- the model loaded independently on CPU;
- unlabeled inference produced valid runs;
- document-ID leak tests passed;
- revisions were verified;
- the dev candidates were identical to the frozen first stage.

The Kaggle job checked the model hash before scoring. The evaluation script refuses a second run.

## 5. Development results, Track 2a (nDCG@10, official scorer)

| System | nDCG@10 | MRR | R@10 | R@100 |
|---|---:|---:|---:|---:|
| A: official BM25 + conversation history | 0.4379 | 0.4620 | 0.5631 | 0.8217 |
| B: frozen first stage | 0.4228 | 0.4296 | 0.5834 | 0.9092 |
| D: fine-tuned reranker alone (descriptive) | 0.4657 | 0.4755 | 0.6466 | 0.9092 |
| **E: B + D, equal-weight RRF** | **0.5514** | **0.5610** | **0.7194** | 0.9092 |

## 6. Gains with 95% confidence intervals

| Comparison | Δ nDCG@10 [95% CI] | p | Relative |
|---|---|---:|---:|
| **E − A (primary)** | **+0.1135 [+0.0845, +0.1411]** | 0.0001 | +25.9% |
| E − B (secondary) | +0.1286 [+0.1073, +0.1498] | 0.0001 | +30.4% |

Method: paired bootstrap, 10,000 resamples, stratified by domain and clustered by conversation.

## 7. Where the gain comes from (exploratory)

- **By turn:** E beats A at every turn depth. The largest gain is at turn 1 (+0.205); the smallest at turn 2 (+0.056).
- **By domain:** E beats A in 9 of 11 domains, most in politics (+0.279), medical sciences (+0.278) and drones (+0.228).
- **Where E trails A:** psychology (−0.052) and earth_science (−0.013). Both are BRIGHT-derived domains, where E also trailed on train.
- **Reranker alone:** on dev it beats both baselines, unlike in cross-validation. This is descriptive and was not tested.

## 8. All subtracks (development set)

| Subtrack | Official BM25 | Final | Gain [95% CI] |
|---|---:|---:|---|
| 1a | 0.1147 | 0.2937 | +0.179 [+0.143, +0.215] |
| 1b | 0.1177 | 0.3067 | +0.189 [+0.151, +0.226] |
| 2a | 0.4379 | 0.5514 | +0.114 [+0.085, +0.141] |

- The Track 1 scores were re-scored from the stored runs with the official scorer and match exactly.
- The Track 2a train cross-validation score is reported separately: 0.5708.

## 9. Paper

- **Files:** `RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf`, built from `paper/reteco_system_paper.tex`.
- **Length:** 6 pages. The body ends on page 4, within the SemEval limit of 5 body pages; references and appendices are not counted.
- **Format:** official ACL style, non-anonymous.
- **Type:** a system-description paper. It claims no new method, no test result, and nothing about typed negatives. TRACE appears only as a falsified idea.

## 10. Reproducibility

- **Instructions:** `REPRODUCIBILITY.md`, which pins every version and gives a command for every reported number. `DEMO_GUIDE.md` gives the exact inference chain for unseen Track 2a questions.
- **Tests:** all pass, and secret scans were clean.

## 11. Presentation

`RETECO_Instructor_Presentation.pdf`, 14 slides. Each results slide names its source file.

## 12. External blockers

- **Conversation history at test time:** the organizers must confirm that the test release provides each turn's `conversation_history`. System E depends on it.
- **Test data:** not yet released.
- **Team name:** `edu_retecode`, given by the instructor and used in the paper title; still to be registered with the organizers under that exact spelling.
- **Task citation:** the task-paper citation is a placeholder.

## 13. Status

**RETECO READY** for instructor review. Official submission needs the items in `REMAINING_WORK_BEFORE_SEMEVAL_SUBMISSION.md`.

## 14. January steps

See `REMAINING_WORK_BEFORE_SEMEVAL_SUBMISSION.md`.
