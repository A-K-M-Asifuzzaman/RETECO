# Phase 1D final protocol (committed before any Phase 1D GPU work)

## Authorization

| Approved | Not approved |
|---|---|
| one full-train Track 2a reranker run | any other experiment, tuning, TRACE, the A/B/C experiment, hidden test, merges, OpenAI, BLP |
| one frozen dev evaluation | |
| the RETECO handoff | |

Compute budget: at most 1.5 Kaggle GPU hours.

## System E (fixed; validated in Phase 1C)

**E = frozen Phase 1A global first stage + trained `BAAI/bge-reranker-base` (arm A) + equal-weight RRF (k = 60).**

- **First stage:** `results/phase1a/first_stage/2a_fs.json` with global weights [1, 1, 0, 0.25] over BM25 + history, BGE + history, BGE + history questions and BGE turn-only. Its dev run is `results/phase1a/first_stage/track2_recor/*/run_2a_fs_dev.trec`, the one Phase 1A scored. The domain-aware first stage is not used.
- **Reranker recipe:** exactly the Phase 1C recipe. `configs/phase1d_units.json` was derived mechanically from the fold-1 unit in `configs/phase1c_units.json`; the only difference is `--fold -1`.

| Item | Setting |
|---|---|
| Checkpoint | revision `2cfc18c9415c912f9d8155881c133215df768a70` |
| Negatives | arm A, 7 per positive |
| Loss | listwise softmax cross-entropy |
| Training | 2 epochs; 8 groups per step, micro-batches of 2 |
| Optimizer | AdamW lr 2e-5, weight decay 0.01, 10% linear warm-up then linear decay, gradient clip 1.0 |
| Precision and seed | fp16 autocast; seed 20270101 |
| Input | 512 tokens, question ≤ 64, passage ≥ 256, most recent history first (`src/reteco/xenc.py`), corrected official `conversation_history` |

- **Training data:** all 2,113 Track 2a train topics; 4,296 positives, each with 7 arm-A negatives. Selection file `results/phase1b/negatives/arms_2a_all.jsonl`, SHA-256 `030a1c6e503e2731eb0e607a99469bc308f5d9129ef261104235dc276a58b3b8`. Built by the same `scripts/build_arms.py` run that left all five fold files byte-identical to Phase 1B. No dev topic or dev label is used.
- **Steps:** 1,074 (2 epochs × 537), against about 860 per fold model, because the epoch count is fixed and the data is 25% larger.
- **Inference:** rerank the first stage's top 100 (`scripts/score_reranker.py`, label-free), then fuse by RRF with weight 1 per list and k = 60. On three fold-2 topics, the script matches the validated Phase 1C Kaggle scores: correlation ≥ 0.999999, largest difference 0.014, identical top 10.

## Before dev is scored (each step recorded)

1. Train once on Kaggle (`reteco-p1d-train`, session capped at 3,300 s).
2. Download the checkpoint and record its SHA-256.
3. Load it on CPU independently.
4. Score unlabeled train questions with it.
5. Confirm the run format and topic coverage.
6. Confirm that document IDs never reach the model.
7. Commit the frozen configuration, `docs/phase1d/FROZEN_MODEL.md`, and record that commit.

## The single dev evaluation (the SECOND look at dev; Phase 1A was the first)

- **Scoring run:** Kaggle `reteco-p1d-dev` loads the checkpoint, checks its SHA-256 and scores the dev candidates. It prints no metric.
- **Evaluation:** `scripts/p1d_dev_eval.py`, run once; it refuses to run a second time. Official numbers come from the organizers' `score_runs.py`.

| System | Definition | Role |
|---|---|---|
| A | official BM25 + conversation history (starter-kit run reproduced exactly in Phase 1A, `results/phase1a/bm25_repro`, dev 0.4379) | baseline |
| B | frozen global first stage (Phase 1A dev 0.4228) | baseline |
| E | B + final reranker, equal-weight RRF | the system under test |
| D | the reranker alone, E's component | reported descriptively, no test |

- **Primary comparison:** E − A. **Secondary:** E − B.
- **Statistics:** paired bootstrap stratified by domain and clustered by conversation, 10,000 resamples, 95% interval, plus a randomization p-value. The same 858 dev topics, qrels, corpus and rules for every system.
- **Also reported:** MRR, R@10, R@100, per-domain and per-turn results (exploratory), inference latency and compute.
- **Reading the outcome:**
  - **E beats A and B:** report the measured gains and treat E as the leading dev-evaluated Track 2a system.
  - **E does not beat A:** report the negative transfer, keep BM25 + history as the fallback, and do no tuning.
  - **Either way:** no further dev evaluation.

## Not done in this phase

No new configurations, no domain-aware candidate lists, no tuning on dev, no hidden test, no BLP.
