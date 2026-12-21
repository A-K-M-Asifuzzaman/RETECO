# Methodology

## Evaluation rules used throughout

- **Official scoring.** Every official number comes from the organizers' `score_runs.py`: nDCG@10, macro-averaged over topics within each domain, then over domains. For per-topic statistics, the same metric is recomputed with pytrec_eval (`pytrec_eval-terrier 0.5.11`).
- **Model selection on train only.**
  - Weights, depths and training choices were picked by grouped five-fold cross-validation on train.
  - Folds are grouped by conversation (Track 2) or question group (Track 1), with seed 20270101 (`configs/folds_train_v1.json`).
  - Dev is scored only after a configuration is frozen and committed.
  - Dev has been looked at twice in the whole project: Phase 1A (all subtracks) and Phase 1D (Track 2a, system E).
- **No leakage features.**
  - Models see text only: question, official history or guidance, and passage text.
  - Document IDs, gold labels and evaluation information never reach a model (`tests/test_no_docid_leak.py`, `src/reteco/xenc.py`).
  - Track 2 history is the official `conversation_history` field, used verbatim.
- **Statistics** (`src/reteco/stats.py`):
  - paired bootstrap, 10,000 resamples, stratified by domain and resampling whole conversations, so dependent turns of one conversation move together;
  - a sign-flip randomization p-value;
  - Holm correction where several tests share a family.
- **Hidden test.** Never accessed.

## Track 1 (Phase 1A; frozen, not retrained)

- **First stage:** weighted RRF of BM25 (Pyserini) and `BAAI/bge-base-en-v1.5` dense retrieval over several renderings of the question (`scripts/run_views.py`, `scripts/fuse_cv.py`). For 1b, only the step-wise guidance released with the questions is used.
- **Final system:** the first stage fused with zero-shot `BAAI/bge-reranker-v2-m3` scores over its top 100. The weights [1.0, 0.25] were chosen on train.
- **Rejected:** the temporal half of the initial TRACE hypothesis was falsified in Phase 1A. Temporally typed negatives could gain at most 0 nDCG@10 even with perfect knowledge, so they are not used.

## Track 2a system E (Phases 1A–1D)

![architecture](figures/architecture.png)

### First stage B (frozen in Phase 1A)

- **Inputs:** weighted RRF (k = 60) of BM25 on turn + history, BGE-base on turn + history, and BGE-base on the turn alone. The weights [1, 1, 0.25] were fit by grouped CV on train (`results/phase1a/first_stage/2a_fs.json`).
- **Also in the config:** a fourth input, BGE on history questions only, which has weight 0.

### Reranker (trained in Phase 1D on all train data)

- **Base model:** `BAAI/bge-reranker-base` (`xiao2024cpack`), revision `2cfc18c9415c912f9d8155881c133215df768a70`.
- **Input packing** (`src/reteco/xenc.py`):
  - 512 tokens: the question gets at most 64, the passage at least 256;
  - history fills the rest, most recent turn first, dropping the oldest turns.
  - Phase 1B found that the earlier left-to-right truncation cut part of the most recent history turn on 54% of history-bearing train topics for the m3 tokenizer, and all of it on 29% (`results/phase1b/truncation_stats.json`). The packing was fixed before any reported training.
- **Training data:**
  - each gold passage is paired with 7 hard negatives drawn from the first stage's top 30 non-gold passages ("arm A", `scripts/build_arms.py`);
  - 4,296 groups from all 2,113 train topics;
  - selection file SHA-256 `030a1c6e…`.
- **Loss and optimizer:**
  - listwise softmax cross-entropy over the 8 passages of a group;
  - 2 epochs, 8 groups per step (micro-batches of 2), 1,074 steps;
  - AdamW, learning rate 2e-5, weight decay 0.01, 10% warm-up then linear decay, gradient clip 1.0;
  - fp16 autocast, seed 20270101.
- **Provenance:** this recipe is the Phase 1B fold-0 recipe, unchanged. Phase 1D differs only in using all folds (`configs/phase1d_units.json` vs `configs/phase1c_units.json`).

### Fusion

1. The reranker re-orders the first stage's top 100.
2. That list is fused with the first stage's full list (depth 1,000) by equal-weight RRF, score Σ 1/(61 + rank₀), where rank₀ counts from 0. Recall@100 is therefore the first stage's.

## How the Track 2a system was chosen

| Phase | Question | Design | Outcome |
|---|---|---|---|
| 1A | Do zero-shot rerankers help Track 2a? | train CV, then one dev look | No: the zero-shot reranker alone scored 0.279 on dev against the first stage's 0.423. The final 2a fusion weight was 0, so the frozen 2a system equalled its first stage. |
| 1B | Do typed negatives beat rank-matched negatives? | precondition gate on fold 0: a reranker trained with standard negatives must beat the first stage | Gate failed: −0.027 for bge-reranker-base. The three-arm experiment was not run. Exploratory: fusion added +0.101 on fold 0. |
| 1C | Does reranker + first-stage fusion beat the best non-reranker system? | plan frozen before folds 1–4 were trained; primary test on folds 1–4 | PASS: E − C +0.055 [0.036, 0.074]; E − B +0.087 [0.069, 0.105]. |
| 1D | Does the frozen E transfer to dev? | retrain once on all train data; freeze; score dev once | see `BASELINE_VS_FINAL_RESULTS.md` |

## Compute

- **Where GPU work ran:** on Kaggle (2× Tesla T4) only. The Mac's GPU was never used.
- **On the Mac (CPU):** BM25, fusion, statistics and smoke tests.
- **Cost by phase:** see `REPRODUCIBILITY.md`.
