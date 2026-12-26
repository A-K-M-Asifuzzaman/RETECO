# Gate G4: automated assessment, 27 December 2026

**G4 is UNRESOLVED. The pilot verdict stays CONDITIONAL PASS, and Stage 1 stays NO-GO.** The registered gate needs the research lead to read the fold-0 BA answers and fix the phrase list. That reading has not been done. What follows is an automated stand-in. It is not a human validation and it does not close the gate.

**The gate, unchanged:** BA abstains on at most 15% of the turns with all gold passages in the top 5 (at most 7 of 53), and more often on turns with none (45).

**Answer in one line:** one of five phrase lists meets both conditions, and it sits exactly on the limit. One more abstention on the all-gold turns would fail it.

## Order of work

1. The phrase lists, the assessment code and an AI reading of all 120 BA answers were committed in `51c937a`, before any rate by gold coverage was computed from them. The reading was made without seeing gold coverage. The primary list was named there.
2. Earlier knowledge that could have influenced the lists: the pilot report had already shown that a list catching every remark fails (75.5%) and that complete abstention never occurs.
3. The resampling check in the last column below was added after the first result. It is descriptive.

## Result by phrase list (BA)

Each list contains the one above it.

| List | All gold (53) | Partial (22) | No gold (45) | Both conditions met? | Resamples that meet both |
|---|---|---|---|---|---|
| Full refusal only | 0 (0%) | 0 (0%) | 0 (0%) | no | 0% |
| **Strict (primary):** says the question cannot be answered, or that there is not enough information | **7 (13.2%)** | 3 (13.6%) | **10 (22.2%)** | **yes, at the limit** | 62% |
| + "cannot confirm/determine …" | 14 (26.4%) | 5 (22.7%) | 18 (40.0%) | no | 4% |
| + "there is no evidence/information …" | 14 (26.4%) | 6 (27.3%) | 21 (46.7%) | no | 4% |
| Any remark that something is missing | 45 (84.9%) | 20 (90.9%) | 44 (97.8%) | no | 0% |

- Strict list, no gold minus all gold: +9.0 points, 95% interval [−7.7, +24.5] (2,000 resamples of conversations). The higher rate without gold passages is not established.
- For B, the strict list matches no answer.

## Answer types

| BA answers | All gold | Partial | No gold |
|---|---|---|---|
| Full refusal | 0 | 0 | 0 |
| Refusal with other content | 7 | 3 | 9 |
| Ambiguous wording | 8 | 3 | 12 |
| Answer with a remark that something is missing | 30 | 14 | 23 |
| Substantive answer only | 8 | 2 | 1 |

How the ambiguous answers are counted decides the outcome:

| Ambiguous answers | All gold | No gold | Both conditions met? |
|---|---|---|---|
| None counted as abstention | 13.2% | 20.0% | yes |
| All counted | 28.3% | 46.7% | no |
| Least favourable split | 28.3% | 20.0% | no |

## Possible errors of the lists

Compared with the AI reading (22 declined, 9 partly, 73 answered, 16 unsure; the unsure ones are left out). The reading comes from the same assistant that wrote the lists, so agreement is not validation.

| List | False positives | False negatives | Precision | Recall |
|---|---|---|---|---|
| Strict | 1 | 5 | 0.94 | 0.77 |
| + "cannot" | 10 | 2 | 0.67 | 0.91 |
| + "no evidence" | 12 | 1 | 0.64 | 0.95 |
| Any remark | 71 | 0 | 0.24 | 1.00 |

The reading's own "declined" rate is 13.2% with all gold and 26.7% with none, which meets the conditions. Counting the unsure answers as declined gives 24.5% and 44.4%, which does not.

## Original and amended measures, kept apart

Unsupported content against the gold passages, BA − B, 95% intervals:

| Measure | All gold | No gold |
|---|---|---|
| Original protocol: every sentence counts | −0.016 [−0.079, +0.057] | −0.103 [−0.178, −0.021] |
| Amendment 1: abstention sentences are not claims | −0.007 [−0.072, +0.064] | −0.096 [−0.170, −0.017] |
| Exploratory: every hedging remark is left out too | −0.004 [−0.072, +0.069] | −0.043 [−0.131, +0.041] |

- **Original and amended conclusion:** the same. BA has less unsupported content where no gold passage was retrieved.
- **Exploratory:** under the widest exclusion the gain is less than half as large and its interval includes zero. Much of BA's apparent gain is hedging, not better-supported claims. This row is post hoc and changes neither conclusion.

## What would settle it

The research lead reads the 120 BA answers and confirms or changes the strict list. The report is then run with `--phrases`. If G4 fails, the plan allows one revision of the P2 wording and a new pilot of BA only, with its own approval.

**Files:** `results/phase2c/g4/` (`phrases_v1.json`, `ai_reading_v1.json`, `assessment.json`). **Rerun (CPU, seconds):** `python scripts/p2c_g4.py`. **Tests:** `tests/test_p2c_g4_auto.py`.
