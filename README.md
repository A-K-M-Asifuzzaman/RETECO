# RETECO (SemEval-2027 Task 1): research codebase

**A K M Asifuzzaman, East Delta University, Bangladesh**

This repository holds our system for evidence retrieval on the [RETECO](https://datascienceuibk.github.io/RETECO/) benchmark (TEMPO + RECOR, data v1.1). The benchmark covers temporal questions (Track 1), multi-turn conversations (Track 2a) and grounded answers (2b, 2c).

> **Status (30 December 2026):** retrieval systems frozen; generator selected; a 120-turn pilot of the full pipeline is done, and the larger generation study has not started.
> **Start here: [`instructor_handoff/RETECO/README.md`](instructor_handoff/RETECO/README.md).**
> The retrieval scores below are development-set results. Generation scores are proxy scores on train folds. No hidden-test result exists yet.

## Results (dev, nDCG@10, official scorer)

| Subtrack | Official BM25 | Our system | Gain [95% CI] | System |
|---|---:|---:|---|---|
| 1a | 0.1147 | **0.2937** | +0.179 [+0.143, +0.215] | BM25 + bge-base hybrid (RRF) + zero-shot bge-reranker-v2-m3 |
| 1b | 0.1177 | **0.3067** | +0.189 [+0.151, +0.226] | same |
| 2a | 0.4379 (with history) | **0.5514** | +0.114 [+0.085, +0.141] | history-aware hybrid first stage + fine-tuned bge-reranker-base, fused back by RRF |

How these numbers were obtained:
- Every choice was made on train cross-validation.
- The development set was scored once per frozen system, twice in total.
- Intervals come from a paired bootstrap clustered by conversation.

Sources: `experiments/registry.csv`, `results/phase1d/dev_eval.json`, and [`instructor_handoff/RETECO/BASELINE_VS_FINAL_RESULTS.md`](instructor_handoff/RETECO/BASELINE_VS_FINAL_RESULTS.md).

This is a system-description contribution built from standard components. It claims no new method.

## How the research went

| Phase | Question | Outcome | Record |
|---|---|---|---|
| 1A | Reproduce the baselines; do hybrid retrieval and zero-shot reranking help? | Baselines reproduced exactly; large Track 1 gains; Track 2a not improved; the TRACE temporal hypothesis falsified | `docs/phase1a/` |
| 1B | Do constraint-typed hard negatives beat rank-matched ones? | Pre-registered precondition failed, so the comparison was not run; no claim either way | `docs/phase1b/` |
| 1C | Does fusing a fine-tuned reranker with the first stage help? | Confirmed on four held-out folds: +0.055 [0.036, 0.074] | `docs/phase1c/` |
| 1D | Final training and one frozen dev evaluation | E 0.5514 vs BM25 + history 0.4379 | `docs/phase1d/` |
| 2B | Which open model answers best from the gold passages? | Granite-4.2-8B leads on both proxy judges (+0.03 to +0.04); its faithfulness is disputed | `docs/phase2b/` |
| 2C, pilot | What do retrieval errors cost, and does an abstention instruction help? | Unsupported sentences rise from 31% to 53%; the instruction produces hedging and lower judge scores; one gate unresolved | `docs/phase2c/` |

The project started from the TRACE proposal in `docs/research_proposal_v1.md`: typed-constraint reranking against near-miss evidence. That proposal is kept as a historical record. Its temporal half was falsified on train (temporally typed negatives could gain nothing even with perfect knowledge), and its typed-negative training was never run because a precondition failed. No submitted system uses TRACE.

## Layout

| Path | Contents |
|---|---|
| `src/reteco/` | data loading, evaluation, fusion, statistics, input packing |
| `scripts/` | retrieval, fusion, training, scoring, analysis |
| `configs/` | frozen configurations, folds, data manifest |
| `tests/` | integrity and unit tests |
| `results/`, `experiments/` | measured results and the experiment registry |
| `docs/` | phase records, task analysis, literature |
| `instructor_handoff/RETECO/` | paper, slides, final report |

## Installation

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements/local.lock
```

Java 21+ is required for the official BM25 (Pyserini). All GPU work runs on Kaggle (`notebooks/kaggle/`).

## Data

```bash
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset \
   --revision c21e10ba8aa60eaa201f60fc4604364469c5ec17 --local-dir data/reteco_v1.1
```

Corpus text is CC BY-SA 4.0 and annotations are CC BY 4.0. The data is not redistributed in this repository.

## Reproduce and test

- Full instructions: [`instructor_handoff/RETECO/REPRODUCIBILITY.md`](instructor_handoff/RETECO/REPRODUCIBILITY.md).
- Inference on new Track 2a questions: [`instructor_handoff/RETECO/DEMO_GUIDE.md`](instructor_handoff/RETECO/DEMO_GUIDE.md).

```bash
for t in tests/test_*.py; do python $t; done
```

## Integrity policy

- Document IDs never enter model inputs, which `tests/test_no_docid_leak.py` enforces. Track 2 IDs encode labels.
- Privileged annotations are never used as test-time input.
- Dev is used only to measure frozen configurations.
- The hidden test set is never inspected.

## Citation and license

Please cite TEMPO (arXiv:2601.09523) and RECOR (Findings of ACL 2026) when using the data. The citation for this work will follow publication.

The code license is to be decided by the author. The data follows the RETECO licenses above.
