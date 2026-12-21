# Remaining work before the official SemEval-2027 submission

Per the SemEval-2027 call for task proposals, system papers are due in February 2027. Confirm the exact dates on the task page.

## Blocking, external

1. **Conversation history at test time.** Get the organizers' confirmation that the test release includes each turn's `conversation_history`. Track 2a system E depends on it. Without it, only the history-free BM25 baseline is available, and no validated system exists.
2. **Test data release.** All results so far are on the development set.

## System submission (January 2027)

3. **Run the frozen pipelines.** Run them for 1a, 1b and 2a exactly as documented in `DEMO_GUIDE.md` §3, with no retuning on dev or test. The Track 2a reranking step runs on Kaggle.
4. **Validate and submit.** Check the runs with the organizers' `format_checker.py`, then submit within the run limit.

## Paper (after test results)

5. **Team name.** `edu_retecode` (given by the instructor) is already in the title. Register it with the organizers under exactly that spelling.
6. **Task citation.** Replace the placeholder `reteco2027task` with the organizers' official BibTeX.
7. **Results.** Add the official test scores and rank, then regenerate `paper/numbers.tex` with `scripts/p1d_numbers.py`.
8. **Earlier manuscript.** Reconcile with `paper/main.tex`: keep any of its prose that agrees with the evidence, and drop the TRACE and typed-constraint claims and the untraceable "0.84" figure.
9. **Literature.** Do a scoped search (SIGIR, ECIR and CIKM 2023–2026; TREC CAsT and iKAT notebooks) before using the word "novel" anywhere.
10. **Final checks.**
    - Re-check the SemEval-2027 paper requirements when they are published.
    - Confirm the body stays within 5 pages (6 for camera-ready).
    - Confirm that author names in the submission system match the PDF.
