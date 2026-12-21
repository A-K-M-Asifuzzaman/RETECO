# Research problem

## Task

SemEval-2027 Task 1 (RETECO) asks systems to retrieve evidence documents for reasoning-heavy questions. Each subtrack is scored by nDCG@10: averaged over topics within a domain, then over domains (`external/RETECO/starter_kit/score_runs.py`).

| Subtrack | Input | Data (RETECO v1.1) | Built on |
|---|---|---|---|
| 1a | a single temporal question | TEMPO-derived domains, 519 dev topics | TEMPO (`abdallah2026tempo`) |
| 1b | the same questions with step-wise guidance released with them | 1,214 dev query units in 484 groups | TEMPO |
| 2a | one turn of a multi-turn conversation plus the official `conversation_history` | 11 domains; 2,113 train turns in 496 conversations; 858 dev turns in 211 conversations | RECOR (`ali2026recor`), BRIGHT-style corpora (`su2024bright`) |

The data is the Hugging Face release `DataScience-UIBK/RETECO-SemEval2027` at revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`, checked against `configs/manifest_v1.1.sha256`.

## Questions this project asked

1. **Baseline reproduction.** Can the organizers' BM25 baselines be reproduced exactly from raw text?
   - Yes, in every domain (Phase 1A; `experiments/registry.csv` rows `P1A-*-BM25REPRO`).
2. **Track 1.** Do standard dense + sparse hybrid retrieval and zero-shot reranking beat BM25 on these temporal questions?
   - Yes, by a wide margin on dev (Phase 1A).
3. **Track 2a, the focus of Phases 1B–1D.** In multi-turn retrieval, how much does a cross-encoder reranker add on top of a history-aware first stage, and how should the two be combined?
   - **Phase 1A:** zero-shot rerankers hurt Track 2a badly, and the first stage alone did not beat BM25 + history on dev.
   - **Phase 1B:** a hypothesis that constraint-typed hard negatives train a better reranker could not be tested. Its precondition failed: a reranker trained on ordinary hard negatives did not beat the first stage on its own.
   - **Phase 1C:** fusing that trained reranker with the first stage did help, which was confirmed on four held-out folds.
   - **Phase 1D:** does that frozen system transfer to dev?

## What is not claimed

- Hybrid retrieval, cross-encoder reranking and reciprocal rank fusion are established techniques (`cormack2009reciprocal`, `nogueira2019passage`, `bruch2023an`). The work is a careful system description with controlled evidence, not a new method.
- Whether constraint-typed negatives help was never tested.
- No result on the hidden test set exists. The hidden test labels were never accessed.
