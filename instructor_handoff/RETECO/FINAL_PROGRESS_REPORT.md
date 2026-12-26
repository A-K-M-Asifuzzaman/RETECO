# RETECO (SemEval-2027 Task 1): progress report, 30 December 2026

**Author:** A K M Asifuzzaman, East Delta University, Bangladesh. **Team name:** `edu_retecode`.

**In short:**
- **Retrieval (1a, 1b, 2a) is finished and frozen.** It beats the official baseline on all three subtracks of the development set.
- **Answer generation (2b, 2c) has first results on train folds.** The generator is chosen and a 120-turn pilot is done. The larger confirmation study has not started.
- **Nothing has been submitted.** No hidden-test result exists. The evaluation opens on 10 January 2027.

This report replaces the one of 21 December. No result in that report has changed. Its compute total has been corrected (section 5).

## 1. Completed experiments

### Retrieval, development set (nDCG@10, official scorer)

| Subtrack | Official BM25 | Our system | Gain [95% CI] |
|---|---:|---:|---|
| 1a | 0.1147 | **0.2937** | +0.179 [+0.143, +0.215] |
| 1b | 0.1177 | **0.3067** | +0.189 [+0.151, +0.226] |
| 2a | 0.4379 (with history) | **0.5514** | +0.114 [+0.085, +0.141] |

- **2a system:** a history-aware hybrid of BM25 and bge-base, fused with a fine-tuned bge-reranker-base. On four confirmatory train folds it scores 0.5658.
- **Main finding:** the reranker alone is weaker than the first stage on every train fold, but fusing the two is best on every fold.
- The development set was scored twice in total: once for all subtracks and once for the final 2a system.

### Generator selection, 2b (train folds 1–4, 1,669 turns, gold passages)

| Model | Judge J1 | Judge J2 | Sentences supported (NLI) |
|---|---:|---:|---:|
| **Granite-4.2-8B** | **0.905** | **0.846** | 0.684 |
| Qwen3.5-9B | 0.871 | 0.816 | **0.720** |
| Qwen3.5-4B | 0.866 | 0.815 | 0.669 |

- Granite leads both rivals on both judges (+0.03 to +0.04, Holm-corrected p = 0.0003).
- Three J2 scores are missing. Granite wins for every possible value of them (125 of 125).

### Pilot of the full pipeline, 2c (train fold 0, 120 turns, 40 judged)

**What imperfect retrieval costs.** Share of answer sentences that the gold passages do not support; lower is better:

| Gold passages in our top five | Turns | Gold passages given | Our retrieved passages | Difference [95% CI] |
|---|---:|---:|---:|---|
| all | 53 | 0.303 | 0.447 | +0.144 [+0.062, +0.219] |
| some | 22 | 0.161 | 0.324 | +0.163 [+0.013, +0.311] |
| none | 45 | 0.397 | 0.737 | +0.340 [+0.237, +0.444] |

On folds 1–4, the top five hold all gold passages for 49% of turns, some for 26% and none for 25%.

**Does an instruction to abstain help?** Difference from the standard prompt:

| Measure | Difference [95% CI] |
|---|---|
| Judge J1, mean score | −0.081 [−0.141, −0.024] |
| Judge J2, mean score | −0.100 [−0.140, −0.058] |
| Unsupported sentences, no gold retrieved, original protocol | −0.103 [−0.178, −0.021] |
| The same, amended protocol (abstention is not a claim) | −0.096 [−0.170, −0.017] |
| The same, with every hedging remark left out (post hoc) | −0.043 [−0.131, +0.041] |

- Both protocols agree: less unsupported content where no gold passage was retrieved. Much of that comes from hedging.
- The model says that something is missing in 76% of answers even when all gold passages are present. It never simply declines.
- The pilot was too small to choose between the two prompts, and no choice was made.

## 2. Pending experiments

| Experiment | State | Needs |
|---|---|---|
| Gate G4 of the pilot (does the model abstain selectively?) | **unresolved** | the author reads 120 answers and fixes the phrase list |
| 2c study on folds 1–4 | not started | G4, then approval; 24–25 GPU hours, or 9.0–9.3 for the standard system alone, before reserve |
| Closed-book baseline (no passages) | not run, no result | part of the same study |
| Prompt ablations for 2b | not run, no result | separate approval |
| Official test runs | not possible yet | test data from 10 January 2027 |

**Why G4 is not closed.** The rule asks for at most 15% abstention when all gold passages are present and a higher rate when none is. An automated check meets it with one phrase list out of five, at 7 of 53 answers, the most the limit allows. The rule also asks for a human reading, which an automated check cannot replace. Details: `docs/phase2c/G4_ASSESSMENT.md`.

## 3. Claims that are not verified

- **Answer quality in the official sense.** The official judge is GPT-4o. Our scores come from two open judge models and an NLI model.
- **Factual correctness.** No person has checked the generated answers. The judges detect a single wrong fact in about 77–81% of test pairs.
- **Granite's faithfulness.** One judge and the NLI check favour Qwen3.5-9B; the other judge favours Granite.
- **Selective abstention.** Not shown; the difference between turns without and with gold passages is +9 points [−8, +25].
- **The cost of retrieval errors** was compared after the pilot had been read. The registered test is the pending study.
- **Novelty.** The paper claims no new method. The literature search was focused, not systematic.
- **Test performance.** Development results do not predict the official ranking.

## 4. Paper and slides

- **Paper:** `RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf`, 8 pages in the official ACL format. The body ends on page 5, the SemEval limit; references and appendices do not count.
- **New since 21 December:** grounded generation (2b and 2c), an abstention analysis, three new appendix tables, seven references, and a statement that an AI assistant was used.
- **Slides:** `RETECO_Instructor_Presentation.pdf`, 17 slides.
- Experimental scores in the new sections are generated from result files, not typed by hand.

## 5. Compute

| Work | Kaggle GPU hours |
|---|---:|
| Full-corpus dense encoding (September) | about 25.4 |
| Retrieval, Phases 1A–1D | 5.5 |
| Generator selection, Phase 2B | 25.2 |
| Pilot, Phase 2C | 1.3 |
| **Total** | **about 57** |

- **Correction:** the report and paper of 21 December gave 5.48 hours as the project total. That covered Phases 1A–1D only and left out the September encoding.
- No paid language-model API was used.

## 6. Reproducibility

- `REPRODUCIBILITY.md` pins every model and gives a command for each number.
- Raw outputs of the generator selection and the pilot are in `results/`, with SHA-256 lists.
- The test suite covers data isolation, statistics, the selection rule and the pilot's gates.

## 7. Questions for the instructor

1. Is `edu_retecode` registered with the organizers under exactly this spelling?
2. Should the paper cover all five subtracks, as it does now, or only retrieval, where the evidence is strongest?
