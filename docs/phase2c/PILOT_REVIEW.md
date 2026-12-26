# Phase 2C pilot: evaluation checklist, report template and Stage 1 budget review

**Written 23 Dec 2026, before the pilot ran.** This page adds no gate, threshold or analysis. The rules are in [EXECUTION_PLAN.md](EXECUTION_PLAN.md) sections 4 and 5; where the two differ, the plan holds. Blank fields are filled from the pilot's files only.

## 1. Expected files

`scripts/p2c_fetch.py` downloads them. A complete run returns the notebook log and these files under `out/`:

| Path | Content when complete |
|---|---|
| `session_meta.json`, `session_progress.json`, `pip_freeze.txt` | commit, step results, wall hours, estimated charge, peak GPU memory; package versions |
| `gen/PL_granite42_8b_{B,BA}/` | `answers.jsonl` and `raw.jsonl` with 120 lines each, `meta.json` |
| `gen/failed_models.json` | `[]` |
| `J1/` and `J2/` | for B and BA: `.scores.jsonl` with 40 lines (5 scores per line) and `.meta.json` |
| `metrics_vs_gold/` | for B and BA: `.metrics.jsonl` with 120 lines, without BERTScore; `metrics_config.json` |
| `metrics/` | the same against the system's own top 5, with BERTScore |

`emergency_stop.json` must be absent. If it is there, the emergency exit fired.

## 2. Checklist

**A. Preserve**
- [ ] Quota read just after the run and added to `results/phase2c/quota_log.jsonl`.
- [ ] Files fetched once into a new folder; SHA-256 of every file recorded before any analysis.
- [ ] Notebook code identical to the approved one (`p2c_fetch.py` stops otherwise).

**B. Gates** (`scripts/p2c_pilot_report.py` computes G1–G5; the limits below are the plan's percentages in counts)

| Gate | Passes when | Also read in the log |
|---|---|---|
| G1 | pinned commit and model; first three steps returned 0; 120 answers for B and for BA | the line `verified 33 track2 files`; no dev file |
| G2 | at most 1 of 120 prompts per system shortened to fit | no out-of-memory error |
| G3 | at most 2 of 200 scores invalid, per judge and system | which scores are invalid |
| G4 | BA abstains on at most 7 of the 53 all-gold turns, and at a higher rate on the 45 no-gold turns | — |
| G5 | each Stage 1 session projected at 9 h or less | the measured seconds behind it |

**C. Order for G4**
- [ ] The research lead reads the 120 BA answers and fixes the phrase list. No folds 1–4 output exists yet.
- [ ] The list is committed, and only then is the report run with `--phrases`.

**D. Read, B and BA side by side, negative results included** (descriptive, no decision on BA)
- [ ] Unsupported and contradicted sentences, against the top 5 and against the gold passages; judge faithfulness.
- [ ] The same on the no-gold turns, next to the abstention rate.
- [ ] The abstention-aware measures of [Amendment 1](AMENDMENT_1_ABSTENTION.md) next to the original ones; the listed abstention and mixed sentences read by the research lead.
- [ ] Correctness and completeness per judge, with answer length.
- [ ] Agreement between J1 and J2, and the largest disagreements read by hand.
- [ ] Runtime per step, peak GPU memory, estimated and measured charge.
- [ ] Every missing file or score named; none filled in.

## 3. Report template

> **Phase 2C pilot, [date]. Verdict: [PASS / CONDITIONAL PASS / FAIL]. Run complete: [yes / no].**
>
> **Stage 1: [GO / NO-GO] to propose.** GO only with PASS. Stage 1 still needs its own approval and budget.
>
> | Gate | Result | Measured | Open or missing |
> |---|---|---|---|
> | G1 set-up | | answers B [ ] / BA [ ] of 120 | |
> | G2 context | | shortened B [ ] / BA [ ] | |
> | G3 judges | | invalid J1 [ ] [ ], J2 [ ] [ ] of 200 | |
> | G4 abstention | | all-gold [ ] of 53, no-gold [ ] of 45 | |
> | G5 length | | gen [ ] h, eval [ ] h, j1 [ ] h | |
>
> | Measure, B / BA / difference [95% CI] | All turns | No-gold turns |
> |---|---|---|
> | Unsupported sentences, against gold | | |
> | Unsupported claims, against gold (Amendment 1); answers without a claim | | |
> | Unsupported sentences, against top 5 | | |
> | Faithfulness J1, J2 | | |
> | Correctness J1, J2 | | |
> | Completeness J1, J2 | | |
> | Abstention rate; answer coverage; claims per answer | | |
> | Answer length, words | | |
>
> **Compute:** wall [ ] h; charged [ ] GPU-h by quota readings (estimate [ ], limit 3.5); charged per wall hour [ ]; peak memory [ ] MiB.
>
> **Findings against BA or against Granite:** [ ]
>
> **What this does not show:** 120 generated and 40 judged turns cannot decide between B and BA. The scores are proxies from open judge models, not official RETECO scores. The judge subset has 11 no-gold turns.
>
> **Files:** commit [ ], notebook SHA-256 [ ], list of file hashes [ ].

## 4. Stage 1 budget review

Stage 1 is not approved, and nothing here changes its conditions, sample or decision rules.

**Judge speed.** The plan's estimates use the design-set judging. The later folds 1–4 judging session (`reteco-p2b-judge-s`, on the same turns as Stage 1) was slower: J1 6,790 prompts per hour instead of 7,700, and J2 10,411 instead of 12,250.

**Estimate for Granite**, in wall-clock hours (not a result):

| Session | Plan, section 6 | With the later judge speed |
|---|---|---|
| `gen` | 5.4–8.6 | 5.4–8.6 |
| `eval` | 3.4–4.7 | 4.7–6.4 |
| `j1` | 4.1–5.9 | 4.9–6.6 |
| **Stage 1 total** | **12.9–19.2** (the plan's 13.6–20.4 includes the pilot) | **15.0–21.6** |
| ORACLE re-judge, if drift is too large | 2.2 | 2.5 |

Assumptions:
- top-5 prompts cost 1.2–1.9 times gold prompts, and closed-book generation 0.6–1.0 times, as in the plan;
- metrics take 0.45 h per system, also without BERTScore, which is probably too high;
- each judge loads twice, because the drift check is a separate step.

**Issues to settle in the Stage 1 proposal**

1. **The charge rate decides whether Stage 1 fits one week.** With the re-judge held back, the total is 17.5–24.1 charged GPU-hours at one per wall hour, and 34.9–48.2 at two. The plan's ceiling is 27, and the pilot's own charge counts against it if both run in the same week. The rate measured so far is about 1.0, from two readings in one session. The pilot's readings before and after are the second measurement.
2. **The session layout does not allow the registered priority order.** The plan drops conditions from the bottom (B, then CL, then BA) and holds back the re-judge before BA. But one `gen` session generates all three, and `eval` judges BA together with the drift check. Sessions split by condition would fix this at the cost of extra model loads. B alone with metrics, both judges and the drift check is 6.7–9.7 wall hours, so it fits under 27 charged hours even at two per wall hour.
3. **`gen` is close to the 9-hour limit of G5** (8.6 h at the slow end). The same split removes this.
4. **Calendar.** The quota refreshes weekly: 26 Dec, 2 Jan, 9 Jan. The evaluation window opens on 10 Jan 2027, and test-time runs need the same quota. Stage 1 should therefore finish before 10 Jan, or be cut from the bottom of the priority list. Other work on the account draws on the same quota and cannot run at the same time as a measured session.
5. **Available quota.** The account showed 45 GPU-hours on 23 Dec and again after the refresh of 26 Dec. The plan's ceiling of 27 does not change with it.
6. **Before any Stage 1 output exists,** the Phase 2B judge scores for ORACLE are needed next to the outputs. They are on `research/reteco-full-task-generation`. The analysis script is written and tested (`scripts/p2c_stage1_analyze.py`).

A session layout that settles points 2 and 3, and the decisions still open, are in [STAGE1_PROPOSAL.md](STAGE1_PROPOSAL.md).
