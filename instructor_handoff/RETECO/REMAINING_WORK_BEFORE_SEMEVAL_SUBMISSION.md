# Remaining work before the official SemEval-2027 submission

The evaluation opens on 10 January 2027 and closes no later than 31 January (task page, read 27 December 2026). Per the SemEval-2027 call for task proposals, system papers are due in February 2027. Confirm the exact dates on the task page.

## Blocking, external

1. **Conversation history at test time.** The task page lists the dialogue history as a Track 2 input. Check the field in the test file when it is released. System E depends on it; without it only the history-free BM25 baseline is available.
2. **Test data release.** All results so far are on the development set.

3. **Submission schema for answers.** The evaluation page asks for JSONL with `turn_id` and `answer`. The platform's schema and samples are to be released before the evaluation.

## Generation study (before 10 January 2027, if approved)

4. **Gate G4.** The research lead reads the 120 pilot answers and confirms or changes the phrase list (`docs/phase2c/G4_ASSESSMENT.md`).
5. **Decision on the study on folds 1–4.** All five sessions need 24.3–25.2 GPU hours, or 28.6–29.5 with the reserve, against a ceiling of 27. The RAG system alone needs 9.0–9.3, or 13.2–13.6 with the reserve. Running it alone before G4 is closed would need a dated amendment by the research lead.
6. **2b and 2c systems.** Without that study, the defaults are Granite with prompt P1 on the gold passages (2b) and on System E's top five (2c). The 2c ranking is System E's, scored by nDCG@10.

## System submission (January 2027)

7. **Run the frozen pipelines.** Run them for 1a, 1b and 2a exactly as documented in `DEMO_GUIDE.md` §3, with no retuning on dev or test. The Track 2a reranking step runs on Kaggle.
8. **Validate and submit.** Check the runs with the organizers' `format_checker.py`, then submit within the run limit.

## Paper (after test results)

9. **Team name.** `edu_retecode` (given by the instructor) is already in the title. Register it with the organizers under exactly that spelling.
10. **Task citation.** Replace the placeholder `reteco2027task` with the organizers' official BibTeX.
11. **Results.** Add the official test scores and rank, then regenerate the number files (`REPRODUCIBILITY.md`).
12. **Earlier manuscript.** Reconcile with `paper/main.tex`: keep any of its prose that agrees with the evidence, and drop the TRACE and typed-constraint claims and the untraceable "0.84" figure.
13. **Literature.** Do a scoped search (SIGIR, ECIR and CIKM 2023–2026; TREC CAsT and iKAT notebooks) before using the word "novel" anywhere.
14. **Final checks.**
    - Re-check the SemEval-2027 paper requirements when they are published.
    - Confirm the body stays within 5 pages (6 for camera-ready).
    - Confirm that author names in the submission system match the PDF.
