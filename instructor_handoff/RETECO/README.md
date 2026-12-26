# RETECO instructor handoff (SemEval-2027 Task 1)

**Author:** A K M Asifuzzaman, East Delta University, Bangladesh. **Date:** 30 December 2026.

This is an instructor-review package; nothing here has been submitted to SemEval. Retrieval scores are development-set or train cross-validation results. Generation scores are proxy scores on train folds. No hidden-test result exists yet.

## Main documents

| # | Item | File |
|---|---|---|
| 1 | Progress report, 30 December: completed, pending and unverified | [FINAL_PROGRESS_REPORT.md](FINAL_PROGRESS_REPORT.md) |
| 2 | Research paper, instructor-review version (8 pages, ACL format) | [RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf](RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf) |
| 3 | Complete LaTeX source | [paper/](paper/): `reteco_system_paper.tex`, `numbers.tex`, `numbers_gen.tex`, `reteco_refs.bib`, `acl.sty`, `acl_natbib.bst`; [slides/](slides/); [figures/](figures/). Rebuild with [build_pdfs.sh](build_pdfs.sh). |
| 4 | Research presentation (17 slides) | [RETECO_Instructor_Presentation.pdf](RETECO_Instructor_Presentation.pdf) |
| 5 | Final experimental results summary | [BASELINE_VS_FINAL_RESULTS.md](BASELINE_VS_FINAL_RESULTS.md); one-page overview in [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) |
| 6 | Reproducibility instructions | [REPRODUCIBILITY.md](REPRODUCIBILITY.md); exact inference commands in [DEMO_GUIDE.md](DEMO_GUIDE.md) |
| 7 | Remaining work before the official SemEval submission | [REMAINING_WORK_BEFORE_SEMEVAL_SUBMISSION.md](REMAINING_WORK_BEFORE_SEMEVAL_SUBMISSION.md) |

## Supporting documents

| Document | Contents |
|---|---|
| [RESEARCH_PROBLEM.md](RESEARCH_PROBLEM.md) | the task and the questions this project asked |
| [METHODOLOGY.md](METHODOLOGY.md) | evaluation rules, systems and how they were chosen |
| [STATISTICAL_VALIDATION.md](STATISTICAL_VALIDATION.md) | every significance test, by phase |
| [ABLATIONS_AND_ERROR_ANALYSIS.md](ABLATIONS_AND_ERROR_ANALYSIS.md) | component ablations, error analysis, negative results |
| [LIMITATIONS.md](LIMITATIONS.md) | evidence, system and process limitations |
| [PAPER_READINESS.md](PAPER_READINESS.md) | formatting, citation and claim checks for the paper |

## Where the evidence lives

| Evidence | Location |
|---|---|
| Raw results | `results/` |
| Experiment registry | `experiments/registry.csv` |
| Phase records | `docs/phase1a` to `docs/phase1d`, `docs/phase2b`, `docs/phase2c` |
| Generator selection (2b) | `docs/phase2b/SELECTION_REPORT.md` |
| Pilot of the full pipeline (2c) and gate G4 | `docs/phase2c/PILOT_REPORT.md`, `docs/phase2c/G4_ASSESSMENT.md` |
| Phase 1D freeze record | `docs/phase1d/FROZEN_MODEL.md` |
| Model checkpoints | not in git (556 MB); locations and SHA-256 hashes in `REPRODUCIBILITY.md` |
