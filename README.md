# TRACE for RETECO (SemEval-2027 Task 1)

Research codebase for **reasoning-oriented retrieval under temporal and conversational constraints** on the
[RETECO](https://datascienceuibk.github.io/RETECO/) benchmark (TEMPO + RECOR, 24 domains, data v1.1).

> **Status (21 December 2026): Phase 1A complete, at its decision gate.**
> - The official BM25 baseline was reproduced exactly from raw data.
> - Hybrid retrieval with a zero-shot reranker more than doubles dev nDCG@10 on Track 1; Track 2 is not improved.
> - The diagnostics withdraw gate DG-1 and drop temporal typing from TRACE.
>
> Start with [`RESEARCH_EXECUTION_STATUS.md`](RESEARCH_EXECUTION_STATUS.md) and [`docs/phase1a/`](docs/phase1a/). No TRACE model has been trained.

## Research question
In RETECO a passage is relevant only if it is on topic **and** satisfies a latent constraint: the required time period (Track 1) or the current conversational need (Track 2). Our train-split diagnostics show two things:
- an oracle that finds the need's whole evidence pool already reaches about 0.84 nDCG@10;
- once queries carry context, the residual errors are dominated by *same-need near-misses*.

TRACE (*Typed-constraint Reranking Against Confounder Evidence*) tests whether two things help:
- training a reranker on **real near-misses typed by the constraint they violate**;
- conditioning it on an **explicit, deployable constraint state**.

It also tests whether this transfers across constraint types and domains. The full rationale, including rejected alternatives, is in [`docs/research_proposal_v1.md`](docs/research_proposal_v1.md).

## Architecture (planned)
```
input → constraint state σ (LLM/rules, input-only) → first stage (BM25 + dense, RRF)
      → TRACE cross-encoder f(σ, requirement, doc)   [trained with constraint-typed near-misses]
      → (1a) requirement aggregation → ranked evidence → (2c) grounded generation
```

## Documents
| File | Content |
|---|---|
| `docs/reteco_task_analysis.md` | tracks, data, metrics, rules, v1.1 changes, reproduced baseline, known dataset issues |
| `docs/literature_review.md` | landscape plus detailed records of the closest works |
| `docs/research_gap_matrix.md` | method × capability matrix; candidate gaps with the 8-question test |
| `docs/related_work_taxonomy.md` | taxonomy |
| `docs/verified_bibliography.md`, `references/papers.bib` | 196 verified references |
| `docs/research_proposal_v1.md` | proposal, math, protocol, Reviewer #2 attack and revision, compute and Kaggle plan |
| `REPRODUCIBILITY.md` | versions, hashes, commands |

## Installation
```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements/local.lock
```
Java 21+ is required for the official BM25 (pyserini analyzer).

## Data
```bash
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset \
   --revision c21e10ba8aa60eaa201f60fc4604364469c5ec17 --local-dir data/reteco_v1.1
```
Corpus text is CC BY-SA 4.0 and annotations are CC BY 4.0. The data is not redistributed in this repository.

## Evaluation
```bash
python scripts/evaluate_runs.py --data data/reteco_v1.1 --runs <run_dir> --split dev --out eval.json
```
The evaluator reports official `pytrec_eval` nDCG@10 under three aggregations (domain-macro, topic-macro, and query-macro for 1b), along with R@k, MRR, MAP@10, turn depth and offline temporal proxies. For significance testing, `src/reteco/stats.py` provides the clustered bootstrap and randomization test with Holm correction.

## Results (dev, measured, domain-macro nDCG@10)
| Experiment | 1a | 1b | 2a (turn) | 2a (+history) |
|---|---:|---:|---:|---:|
| Official BM25, reproduced (`T*-BM25-001`) | 0.1147 | 0.1177 | 0.1827 | 0.4379 |
| Hybrid BM25 + BGE, weights by train CV (`P1A-T*-HYBRID`) | 0.2745 | 0.3051 | — | 0.4228 |
| Hybrid + zero-shot bge-reranker-v2-m3 (`P1A-T*-FINAL`) | 0.2937 | 0.3067 | — | 0.4228 |
| BM25, HTML-stripped queries (`T1A/T1B-BM25CLEAN-001`) | 0.1249 | 0.1235 | — | — |
| BM25, turn + previous questions only (`T2A-BM25HISTQ-001`) | — | — | — | 0.2877 |
| BM25, turn + last Q/A only (`T2A-BM25WIN1-001`) | — | — | — | 0.4038 |

The official rows match the published starter-kit numbers exactly. Significance tests for the variants are in `docs/reteco_task_analysis.md` §6.6. Further rows are added only from `experiments/registry.csv`.

## Integrity policy
- Document IDs never enter model inputs; this is enforced by `tests/test_no_docid_leak.py`, because Track 2 IDs encode labels.
- Privileged annotations are never used as test-time input.
- Dev is used only to measure frozen configurations.
- The hidden test is never inspected.

## Citation
Please cite TEMPO (arXiv:2601.09523) and RECOR (Findings of ACL 2026) when using the data. The citation for this work will follow publication.

## License
Code license to be decided by the authors. Data follows the RETECO licenses above.
