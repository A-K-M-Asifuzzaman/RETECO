# Paper readiness

**Status: instructor-review version complete. Not submitted, not peer reviewed.**

## Files

| What | Where |
|---|---|
| PDF | `RETECO_SemEval2027_Task1_Paper_InstructorReview.pdf` (8 pages: body on pages 1–5, then Limitations, Ethics, references and four appendices) |
| Source | `paper/reteco_system_paper.tex` |
| Numbers | `paper/numbers.tex` (`scripts/p1d_numbers.py`) and `paper/numbers_gen.tex` (`scripts/p2_numbers.py`), generated from `results/`; every macro names its source file |
| Bibliography | `paper/reteco_refs.bib`, the 33 cited entries plus 2 for the task and its data |
| Style files | `paper/acl.sty`, `paper/acl_natbib.bst`, the official files from github.com/acl-org/acl-style-files |
| Figure | `figures/architecture.tex` (TikZ) |
| Build | `./build_pdfs.sh` (tectonic) |

## Formatting against the SemEval requirements

Checked 21 December 2026 against [semeval.github.io/paper-requirements.html](https://semeval.github.io/paper-requirements.html) and [semeval.github.io/system-paper-template.html](https://semeval.github.io/system-paper-template.html). These pages state the general rules; no SemEval-2027-specific page was found, so re-check them when the 2027 call is published.

| Requirement | Status |
|---|---|
| Style files of the co-located *ACL conference | official `acl.sty` in `preprint` mode: non-anonymous, page numbers shown for review |
| Not anonymous (SemEval papers carry author names) | author: A K M Asifuzzaman, East Delta University, Bangladesh |
| At most 5 pages for a single-task system paper; references and appendices not counted | the body ends on page 5 |
| Title "Team Name at SemEval-2027 Task 1: …" | **done:** team name `edu_retecode` (given by the instructor) is in the title; its spelling must match the name registered with the organizers |
| Cite the task description paper (placeholder allowed until the official BibTeX is released) | placeholder `reteco2027task`, clearly labelled |
| State the data language | "English", in the abstract and introduction |
| Code URL if released | the repository URL is in the introduction |
| Recommended outline: introduction, background, system overview, experimental setup, results, conclusion | followed; Analysis, Limitations, Ethics and Appendices added |

## Citation and numerical checks

**Citations:**
- All 35 citation keys resolve: no undefined citations or references, and no BibTeX warnings.
- Entries come from the committed, previously verified `references/papers.bib`.
- Three venue fields were completed from their DOIs:
  - CAsT 2020 → TREC 2020, NIST SP 1266;
  - Gao et al. → ECIR 2021, LNCS 12657;
  - Pradeep et al. → ECIR 2022, LNCS 13185.
- The two 2026 additions (Caraman & Silaghi; Wang) were checked against the papers' own text.
- Seven entries were added on 27 December for the generation part. Five were checked against arXiv or Crossref that day (BERTScore, TRUE, Laurer et al., Chen et al., Joren et al.); two come from the verified `references/papers.bib` (Lewis et al., Zheng et al.).

**Numbers:**
- Every score is a macro generated from `results/` (`numbers.tex`).
- The macros were regenerated after the dev evaluation. A minus-sign typography change left every value unchanged (checked by diff).

## Claims

The paper claims:
- an exact baseline reproduction;
- the Track 1 hybrid gains;
- the Track 2a fusion result (cross-validation, then the single dev evaluation);
- per-turn, per-evidence and per-domain analyses, labelled exploratory;
- ranking rather than recall as the Track 2a limit;
- the history-truncation fix, reported as a correctness fix with no measured gain;
- the generator selection and the 2c pilot, labelled as proxy scores on train folds;
- gate G4 as unresolved;
- the negative results.

It discloses the use of an AI assistant for coding, analysis and drafting.

It claims **no new method**, **no test result**, and **nothing about typed negatives** in either direction. TRACE appears only as a falsified idea.

## The earlier manuscript `paper/main.tex` (your uncommitted edits; not modified)

Its framing contradicts the evidence:
- **TRACE.** The title and abstract present "Typed-Constraint Reranking" with TRACE. TRACE was falsified, and the typed-negative training was never run.
- **The 0.84 oracle.** The abstract's "0.84 oracle" does not appear in `results/phase1a/bottleneck_final.json`. That file gives 0.919 for perfectly re-ordering the top 100 in Track 2a.

Use the instructor-review paper as the basis, and carry over any of your own prose that agrees with the evidence.

## Open before official submission

See `REMAINING_WORK_BEFORE_SEMEVAL_SUBMISSION.md`.
