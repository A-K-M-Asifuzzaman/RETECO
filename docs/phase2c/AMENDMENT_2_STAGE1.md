# Phase 2C, Amendment 2: Stage 1 approved with gate G4 open

**Dated 27 December 2026, before any answer on folds 1–4 was generated with retrieved passages.**

**Decision.** The research lead approved Stage 1 on 27 December 2026 ("You can run stage 1"), after receiving the G4 assessment and the pilot results.

**This departs from the plan.** The plan makes Stage 1 eligible only after a pilot verdict of PASS. The verdict is CONDITIONAL PASS, because G4 needs the research lead's own reading of the BA answers. That reading has not been done. G4 is not marked as passed, and the pilot verdict does not change.

**What had been seen:** the whole fold-0 pilot, including the automated G4 assessment and the exploratory comparison of B with ORACLE. Stage 1 uses other turns (folds 1–4), but its questions are no longer blind to the pilot's direction.

## What runs

| Order | Session | Content | Upper estimate, hours | Session cap, hours |
|---|---|---|---|---|
| 1 | `b-gen` | B answers and metrics | 4.8 | 6 |
| 2 | `b-judge` | J1 and J2 on B, drift checks | 4.9 | 7 |
| — | reserve | ORACLE judged again, only if the drift is too large | 4.3 | — |
| 3 | `cl` | closed-book answers, metrics, J1, drift check | 6.6 | 8 |
| 4 | `ba-gen` | BA answers and metrics | 4.8 | 6 |
| 5 | `ba-judge` | J1 and J2 on BA, drift checks | 4.9 | 7 |

- **B and CL do not depend on G4,** which tests BA only. They run first, in the registered priority order.
- **BA waits for the research lead's phrase list.** G4 exists to decide whether BA goes on to Stage 1, and the plan asks for the list before anyone looks at output on folds 1–4. If the list makes G4 fail, the plan's rule for BA applies: one revision of the prompt, or BA is dropped.
- **The list `strict` in `results/phase2c/g4/phrases_v1.json`** (commit `51c937a`) stays the provisional list. It was fixed before any of this output existed.

## Settings of the Stage 1 proposal, now fixed

1. **Session split:** five sessions, one condition each.
2. **BA and B are judged in different sessions.** If the drift check of `ba-judge` exceeds the registered limits, B is judged again in the same session conditions before the BA rule is applied. Without that, B is kept.
3. **Invalid judge scores** are never filled in. BA passes only if it would also pass with every missing pair set to the worst value for BA.
4. **Budget:** 27 charged GPU hours in total, the ceiling already in the plan. A session is not launched if the hours already charged plus its upper estimate exceed 27. The charge is read from the quota before and after each session.
5. **One session at a time,** on `asifxzaman`. A failed session is not rerun automatically.

Everything else stays as registered: turns, prompts, models, revisions, judges, margins, drift limits, statistics and the BA rule. No dev or test file is read.
