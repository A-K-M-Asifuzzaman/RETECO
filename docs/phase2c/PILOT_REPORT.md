# Phase 2C pilot report, 26 December 2026

**Verdict: CONDITIONAL PASS. The run is complete. Stage 1: NO-GO for now.** Gate G4 is open: the research lead has not yet fixed the abstention phrase list. Only a PASS makes Stage 1 eligible for its own approval.

The pilot compares two systems on fold 0. Both use Granite-4.2-8B and the same five retrieved passages. **B** uses prompt P1. **BA** uses P2, which adds an instruction to say what is missing instead of guessing. 120 turns were generated and 40 of them judged.

## 1. Gates

| Gate | Result | Measured |
|---|---|---|
| G1 set-up | PASS | 120 of 120 answers for B and BA; pinned commit and models; all five steps returned 0; no dev or test file downloaded |
| G2 context | PASS | no prompt shortened; no out-of-memory error |
| G3 judges | PASS | 0 of 200 scores invalid for each judge and system |
| G4 abstention | **OPEN** | needs the phrase list, see section 2 |
| G5 session length | PASS | projected `gen` 8.7 h, `eval` 8.1 h, `j1` 6.4 h; limit 9 h, so `gen` passes narrowly |

## 2. BA hedges almost everywhere

Two counts from [Amendment 1](AMENDMENT_1_ABSTENTION.md) were fixed before the run. Neither is the G4 phrase list.

| Share of answers | B, all gold retrieved (53) | BA, all gold retrieved (53) | B, no gold (45) | BA, no gold (45) |
|---|---|---|---|---|
| Says that something is missing | 1.9% | **75.5%** | 22.2% | **91.1%** |
| Abstains completely | 0% | 0% | 0% | 0% |

- BA usually answers and then adds a sentence such as "The passages do not specify …", even when all gold passages are present. It is not selective.
- The first count is too low: passive wording ("is not specified in the provided text") is not caught by rule version 1.
- **What this means for G4** (BA at most 15% on all-gold turns, and higher on no-gold turns):
  - A list that catches every such remark fails, with at least 75.5% against 15%.
  - A list that counts only complete abstention also fails, because 0% is not higher than 0%.
  - A list for answers that decline the main question lies in between. Its rates were deliberately **not** computed, so that the list is not chosen by its result.

## 3. Results

Differences are BA − B with 95% bootstrap intervals clustered by conversation (2,000 resamples). They are descriptive and not corrected for multiple comparisons.

**Unsupported content (NLI, lower is better)**

| Measure | Turns | n | B | BA | Difference [95% CI] |
|---|---|---|---|---|---|
| Unsupported sentences against gold, original | all turns | 120 | 0.533 | 0.467 | −0.067 [−0.116, −0.014] |
| | no gold | 45 | 0.737 | 0.634 | −0.103 [−0.178, −0.021] |
| Unsupported claims against gold, Amendment 1 | all turns | 120 | 0.534 | 0.478 | −0.056 [−0.104, −0.006] |
| | no gold | 45 | 0.749 | 0.653 | −0.096 [−0.170, −0.017] |
| | all gold | 53 | 0.447 | 0.440 | −0.007 [−0.072, 0.064] |
| Unsupported claims against the retrieved top 5, Amendment 1 | all turns | 120 | 0.225 | 0.202 | −0.023 [−0.073, 0.023] |
| | no gold | 45 | 0.308 | 0.278 | −0.031 [−0.124, 0.050] |
| Contradicted claims against the top 5, Amendment 1 | no gold | 45 | 0.017 | 0.049 | **+0.032 [0.003, 0.069]** |
| Answers with any unsupported claim against gold | no gold | 45 | 0.911 | 0.889 | −0.022 [−0.122, 0.104] |

The original and amended definitions point the same way on the no-gold turns, so the pilot is not protocol-sensitive. Every answer of both systems makes at least one claim.

**Judge scores (0 to 1, higher is better, 40 turns)**

| Measure | Judge | B | BA | Difference [95% CI] |
|---|---|---|---|---|
| Mean of five dimensions | J1 | 0.904 | 0.823 | **−0.081 [−0.141, −0.024]** |
| | J2 | 0.839 | 0.739 | **−0.100 [−0.140, −0.058]** |
| Completeness | J1 | 0.825 | 0.713 | −0.113 [−0.196, −0.036] |
| | J2 | 0.794 | 0.688 | −0.106 [−0.162, −0.056] |
| Correctness | J1 | 0.912 | 0.875 | −0.037 [−0.109, 0.033] |
| | J2 | 0.881 | 0.794 | −0.087 [−0.140, −0.033] |
| Faithfulness | J1 | 0.869 | 0.875 | +0.006 [−0.063, 0.079] |
| | J2 | 0.762 | 0.662 | −0.100 [−0.145, −0.051] |
| Faithfulness, no gold (11 turns) | J1 | 0.727 | 0.864 | +0.136 [0.023, 0.250] |
| | J2 | 0.727 | 0.659 | −0.068 [−0.159, 0.023] |

- **Agreement:** both judges saw a difference on 20 of 40 turns, and agreed on its direction on 19 of those 20. J1 scores higher than J2 by 0.065 for B and 0.084 for BA.
- **Length:** BA answers are 9.7 words longer [3.1, 16.3], at 133.9 against 124.2.

## 4. Reading

- **For BA:** fewer unsupported sentences against the gold passages, under both definitions, mainly where no gold passage was retrieved.
- **Against BA:**
  - Both judges score it clearly lower. The Stage 1 rule allows a loss of 0.02 on each judge's mean; the pilot estimates are 0.08 and 0.10.
  - Its statements are not measurably better supported by the passages it was given, and on no-gold turns more of them contradict those passages.
  - The judges disagree on whether it is more faithful.
- **Against Granite in general:** without gold passages, about three quarters of B's claims are not supported by the gold passages, and about 31% are not supported by its own retrieved passages.
- **No decision on BA.** The adoption rule applies to Stage 1 only. If Stage 1 looked like this pilot, BA would be rejected.

**What this does not show.** 120 generated and 40 judged turns cannot decide between B and BA. The scores are proxies from open judge models and an NLI model, not official RETECO scores and not human checks of facts. The no-gold turns are over-represented on purpose, so averages over all turns do not estimate performance on the task.

## 5. Compute

| | |
|---|---|
| Run | `asifxzaman/reteco-p2c-pilot`, version 1, pushed 13:27 UTC, first seen running 16:33, seen complete 17:48 |
| Wall time in the notebook | 1.298 h |
| **Charged, by quota readings** | **1.30 GPU-hours** (0.17 before, 1.47 after); limit 3.5 |
| Charged per wall hour | 1.00. The notebook's cautious estimate, at two per hour, was 2.93 |
| Peak memory | 13,731 MiB on each T4 |
| Failures | none; no rerun |

## 6. Stage 1 hours, recalculated

Wall hours at the pilot's own speed. At the measured rate they equal charged hours.

| Session of the [proposal](STAGE1_PROPOSAL.md) | Earlier estimate | From the pilot |
|---|---|---|
| `b-gen` | 3.3–4.8 | 4.4 |
| `b-judge` | 3.4–4.8 | 4.5–4.9 |
| `cl` | 3.5–4.2 | 6.3–6.6 |
| `ba-gen` | 3.3–4.8 | 4.5 |
| `ba-judge` | 3.4–4.8 | 4.5–4.9 |
| **All five** | 16.7–23.4 | **24.3–25.2** |
| Reserve: ORACLE re-judge if drift is too large | 2.5 | 4.3 |

- **All five sessions with the reserve need 28.6–29.5 hours, above the plan's ceiling of 27.** B alone needs 9.0–9.3, or 13.2–13.6 with the reserve.
- These are probably high. The judges ran only 400 prompts here, at 4,240 (J1) and 4,373 (J2) per hour, against 6,790 and 10,411 on the large Phase 2B batch. Model loading inside the metrics step is scaled up too, and CL is assumed to be as slow as B.
- The ranges are one or two loads per judge.

## 7. Open before Stage 1

1. **G4:** the research lead reads the 120 BA answers and fixes the phrase list. The list is committed, and only then is the report run with `--phrases`.
2. **If G4 fails,** the plan allows one revision of the P2 wording and one new pilot of BA only (about 0.5 GPU-hours, with its own approval). If that fails too, BA is dropped and reported as a negative result.
3. **The abstention rule** may be revised once, together with the phrase list. Passive wording is the known gap.
4. **Not yet done:** the largest judge disagreements and the listed abstention and mixed sentences have not been read by a person.
5. **Decisions 1, 2, 3 and 6** of the Stage 1 proposal, including the budget.

## 8. Files

- All returned files: `results/phase2c/pilot_run/`, with `SHA256SUMS` made before the analysis, and `report.json` with every table.
- Notebook SHA-256 `1ff4bd2f57743346683c633d46d2e72c9e358571f64a8691576c02f2c8daa28f`; the code that ran was compared with it and is identical. Running code: commit `39601fda60abbb0c0b4fcc5f0292da0261b780ca`.
- Quota readings: `results/phase2c/quota_log.jsonl`.

## 9. Addendum, 27 December 2026 (sections 1–8 unchanged)

**G4.** An [automated assessment](G4_ASSESSMENT.md) was made. The gate stays open because it needs the research lead's own reading, so the verdict is still CONDITIONAL PASS and Stage 1 is still NO-GO. No GPU session was started.

**What imperfect retrieval costs (exploratory).** The same generator, prompt and decoding were run on the same 120 turns in Phase 2B with the gold passages (ORACLE). This comparison was made after the pilot was read. The registered B-against-ORACLE test belongs to Stage 1.

| Gold passages in the top 5 | n | ORACLE | B | B − ORACLE [95% CI] |
|---|---|---|---|---|
| all | 53 | 0.303 | 0.447 | +0.144 [+0.062, +0.219] |
| some | 22 | 0.161 | 0.324 | +0.163 [+0.013, +0.311] |
| none | 45 | 0.397 | 0.737 | +0.340 [+0.237, +0.444] |
| all turns | 120 | 0.312 | 0.533 | +0.221 [+0.171, +0.276] |

- The measure is the share of sentences that the gold passages do not support. It also counts sentences that rest on retrieved passages outside the gold set, so not every one is an error.
- J1 mean score on the 40 judged turns: ORACLE 0.931, B 0.904, difference −0.028 [−0.085, +0.028]. The judge saw different passages in two separate sessions.

**Coverage of System E's top 5 on folds 1–4 (1,669 turns, out of fold):** all gold passages 48.8%, some 26.4%, none 24.8%. "None" falls from 39.4% at turn 1 to 16.4% from turn 5 on.

Source: `results/phase2c/exploratory.json`, made by `scripts/p2c_exploratory.py`.
