# Research execution status

Updated 27 December 2026.

## Current state

| Phase | State |
|---|---|
| 1A–1D, retrieval | complete and frozen; merged into `main` |
| 2B, generator selection | complete: Granite-4.2-8B, prompt P1 (`docs/phase2b/SELECTION_REPORT.md`) |
| 2C, pilot | run once on 26 December, 1.30 GPU hours: CONDITIONAL PASS (`docs/phase2c/PILOT_REPORT.md`) |
| 2C, gate G4 | unresolved: needs the research lead's reading (`docs/phase2c/G4_ASSESSMENT.md`) |
| 2C, Stage 1 (folds 1–4) | not started, not authorized |

The Phase 2 work is on research branches with open pull requests. The rest of this page is the Phase 1 record of 21 December.

## Phase 1 record

**Phase 1D is complete.** The final Track 2a reranker was trained once, frozen and evaluated on dev once; the RETECO handoff is in `instructor_handoff/RETECO/`. All work is merged into `main`.

## Where things are

**Branches:** every phase was developed on its own research branch, reviewed as a pull request, and merged into `main` on 21 December 2026:

| PR | Phase |
|---|---|
| #1 | Phase 1A |
| #2 | Phase 1B |
| #3 | Phase 1C |
| #4 | Phase 1D |
| #5 | final instructor package |

**Data:** RETECO v1.1 at Hugging Face revision `c21e10b`.

**GPU** (Kaggle only, never the Mac's GPU):

| Phase | GPU hours |
|---|---:|
| 1A | 3.05 |
| 1B | 0.56 |
| 1C | 1.20 |
| 1D | 0.67 (0.53 training + 0.14 dev scoring; budget 1.5) |
| **Total** | **5.48 of the weekly 30** (resets 26 December) |

**Final Track 2a checkpoint:**
- SHA-256 `95945928be2db51f145b10e144758a21b893fc23755f05cd2d03b5405343141c`;
- stored in `results/phase1d/kaggle_train/p1b/final_A_all/model/` (not in git; hash checked again on 27 December).

**OpenAI API:** not used.

## Final systems (dev, nDCG@10; dev looked at twice: Phase 1A for all subtracks, Phase 1D for 2a; no hidden-test score exists)

| Track | System | Dev | BM25 baseline | Evidence |
|---|---|---:|---:|---|
| 1a | `P1A-T1A-FINAL` hybrid + zero-shot reranker | 0.2937 | 0.1147 | `results/phase1d/track1_repro.json` |
| 1b | `P1A-T1B-FINAL` | 0.3067 | 0.1177 | same |
| 2a | `P1D-T2A-FINAL-DEV`: frozen first stage + bge-reranker-base trained on all train data, equal-weight RRF | **0.5514** | 0.4379 (with history) | `results/phase1d/dev_eval.json`; E − A +0.1135 [0.0845, 0.1411] |

For Track 2a, the train out-of-fold score was 0.5708 (`P1C-T2A-FUSION-OOF`), kept separate from dev.

**Start here:** `instructor_handoff/RETECO/EXECUTIVE_SUMMARY.md`.

## Stop point

After Phase 1D there are:
- no more retrieval experiments;
- no further dev evaluation (`scripts/p1d_dev_eval.py` refuses to run);
- no BLP and no merges.

**Next:** the January test release; see `instructor_handoff/RETECO/DEMO_GUIDE.md` §3. It is blocked on the organizers confirming that `conversation_history` is provided at test time.

## Rules this project keeps

- Select on train folds only. Dev is scored once per frozen configuration.
- Document IDs never reach a model. Track 1 guidance is read only for fields released with the test questions. Track 2 history is the official `conversation_history`, verbatim.
- Every reported number is generated from `results/` by `scripts/phase1a_tables.py` or recorded in `experiments/registry.csv`.

## Resume

```bash
cd "/Volumes/ssd(mac)2/RETECO/RETECO" && git checkout main && git pull
export JAVA_HOME=/opt/homebrew/opt/openjdk@25/libexec/openjdk.jdk/Contents/Home JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib
.venv/bin/python scripts/p1b_first_stage_oof.py && .venv/bin/python scripts/build_arms.py   # rebuild the ignored inputs
for t in tests/test_*.py; do .venv/bin/python $t; done
.venv/bin/python scripts/p1b_analyze.py probe results/phase1b/kaggle/probe/p1b   # needs the Kaggle outputs
```

To re-run the Phase 1C analysis (needs the Kaggle outputs):

```bash
.venv/bin/python scripts/p1c_analyze.py --units results/phase1b/kaggle/probe/p1b results/phase1c/kaggle/p1b
```

Phase 1D (final training, single dev evaluation, handoff) is done; see `docs/phase1d/` and `instructor_handoff/RETECO/`.
