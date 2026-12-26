# Stage 1 proposal: one condition per session

**Status (26 Dec 2026): proposal, not approved.** The pilot has not run, so all hours are estimates from Phase 2B logs. The conditions, turns, prompts, judges and decision rules in [EXECUTION_PLAN.md](EXECUTION_PLAN.md) stay as registered. Stage 1 also needs a pilot verdict of PASS, its own approval and its own budget.

## 1. Why split

The planned `gen` session writes B, CL and BA together, and the judging sessions mix them too. The registered priority order (B, then CL, then BA) and the reserve for re-judging ORACLE cannot be followed that way. With one condition per session, work can stop after any row below and still leave a complete result.

## 2. Sessions

Wall-clock hours on T4 ×2, for Granite. Judge speed is the slower one measured on folds 1–4.

| Order | Session | Steps | Hours | After it |
|---|---|---|---|---|
| 1 | `b-gen` | B answers; metrics against the top 5 and the gold passages | 3.3–4.8 | hallucination of B, and B against ORACLE without judges |
| 2 | `b-judge` | J1 and J2 on B; 100-turn drift check for both | 3.4–4.8 | **the central 2c result: B against ORACLE** |
| — | reserve | ORACLE re-judge, only if drift is too large | 2.5 | |
| 3 | `cl` | CL answers, metrics, J1, J1 drift check | 3.5–4.2 | what the model says without evidence |
| 4 | `ba-gen` | BA answers and metrics | 3.3–4.8 | abstention and hallucination of BA |
| 5 | `ba-judge` | J1 and J2 on BA; drift check for both | 3.4–4.8 | the registered BA rule |
| | **Total** | | **16.7–23.4** | with the reserve: 19.2–25.9 |

- The three-session layout was estimated at 15.0–21.6 hours, so splitting costs about 2 hours of extra loading.
- No session is estimated above 5 hours, against the 9-hour limit of gate G5.
- The sessions run one at a time. Quota is read before and after each.

## 3. Budget

| Charged per wall hour | B only (1–2) | B and CL (1–3) | All five | All five with the reserve |
|---|---|---|---|---|
| 1.0 (measured in Phase 2B) | 6.6–9.6 | 10.1–13.8 | 16.7–23.4 | 19.2–25.9 |
| 2.0 (cautious bound) | 13.3–19.2 | 20.2–27.6 | 33.3–46.8 | 38.3–51.8 |

- The plan's ceiling is 27 charged hours. At 1.0 everything fits, but not in the same week as the pilot (up to 3.5). At 2.0 only B fits safely.
- **After the pilot,** replace the hours with its measured seconds and the rate with its measured charge.
- **Calendar:** the quota refreshes on 2 and 9 January, and the evaluation window opens on 10 January. Sessions 1 and 2 should end first; 3 to 5 follow only if they end before 9 January.
- **Shared quota:** another project uses the same account. One GPU session runs at a time.

## 4. Analysis

`scripts/p2c_stage1_analyze.py` implements section 5 of the plan. It accepts outputs from any number of sessions, and B alone is enough for a report. It refuses incomplete or mismatched outputs. It was written before any 2C output existed and tested on made-up outputs only (`tests/test_p2c_stage1_analyze.py`). It adds nothing to the BA rule except the stricter handling of missing scores in decision 3.

## 5. Decisions for the research lead, before any folds 1–4 output

1. **Session split.** Approve the five sessions above, or keep three.
2. **BA and B are judged in different sessions after the split.** Each has its own drift check, but the plan says only what drift means for ORACLE. *Proposal:* if the drift check of `ba-judge` exceeds the registered limits, B is judged again in the same session conditions (2.4–3.9 hours) before the BA rule is applied; without that, B is kept.
3. **Invalid judge scores.** The plan does not say how to treat them. The script never fills them in. BA passes only if it would also pass with every missing pair set to the worst value for BA.
4. **The hallucination measure penalizes honest abstention.** The registered rule needs fewer unsupported sentences for BA on the no-gold turns. The sentence check has no notion of abstention, so "I do not have enough information to answer" can count as an unsupported claim.
   - Evidence from the Phase 2B fold-0 outputs, found with a loose word search: 250 answers contained an abstention-like sentence. At least 21 of those 282 sentences were counted as unsupported and at least 107 as supported; the rest cannot be told apart. The only answer made up entirely of abstention scored 100% unsupported.
   - So BA could fail this condition by doing what it was asked to do.
   - *Proposal:* a dated amendment, registered before the pilot runs, that does not count abstention sentences as claims. The phrase list is the one fixed at gate G4, and the original count is still reported.
   - This makes the condition easier for BA. The three non-inferiority conditions still guard against abstaining too often. Without an amendment the registered count decides, and the script reports the other one as descriptive.
5. **One registered breakdown cannot be computed.** "Number of non-gold passages at a fixed gold count" never varies, because every turn has exactly five passages. The script reports the breakdown by the number of gold passages instead.
6. **Budget.** Set the Stage 1 ceiling once the pilot's charge is known.
