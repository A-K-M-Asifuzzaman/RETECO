# Demo guide

All commands run from the repository root with `.venv/bin/python`. Every step marked **CPU** has been run on a Mac without a GPU. Steps marked **Kaggle** need the GPU notebook.

## 1. Show a frozen number reproducing (CPU, about 1 minute, no model)

```bash
S=$(mktemp -d)
for d in results/phase1a/final/track1_tempo/*/; do
  mkdir -p $S/track1_tempo/$(basename $d)
  cp $d/run_1a_final_dev.trec $S/track1_tempo/$(basename $d)/run_1a_dev.trec
done
.venv/bin/python external/RETECO/starter_kit/score_runs.py --data data/reteco_v1.1 --runs $S --subtrack 1a --split dev
```

This prints `"macro_ndcg_cut_10": 0.2936927…`. The same procedure gives 1b 0.3066777 (`results/phase1d/track1_repro.json`) and Track 2a system E (`results/phase1d/dev_runs/E`, `results/phase1d/dev_eval.json`).

## 2. Show the Track 2a reranker on one conversation (CPU, about 1–2 minutes)

```bash
.venv/bin/python scripts/score_reranker.py --data data/reteco_v1.1 --split train \
  --cands results/phase1a/first_stage --model_dir <CHECKPOINT>/model \
  --out /tmp/demo_2a --domains drones --limit 3
head -3 /tmp/demo_2a/E/track2_recor/drones/run_2a_train.trec
```

- `<CHECKPOINT>` is the frozen final model (`REPRODUCIBILITY.md`, "Checkpoint").
- The script reads no qrels. With `--split test` it runs unchanged on unlabeled questions.

## 3. Exact inference on unseen Track 2a questions (the January test release)

**Precondition (external): the test release must provide each turn's `conversation_history`, the field system E reads. Until the organizers confirm this, the pipeline cannot be run on test as designed. The fallback, if history is not provided, is in step 3e.**

Assume the test files arrive as `data/reteco_v1.1/track2_recor/<domain>/benchmark_test.json`, in the same schema as dev. `src/reteco/data.py` treats split `test` as unlabeled.

### 3a. BM25 on turn + history (CPU)

```bash
python scripts/run_views.py --retriever bm25 --views 2a_hist --splits test --out results/phase1a/bm25
```

### 3b. BGE dense on turn + history (CPU query encoding)

Corpus embeddings are already cached in `embeddings/`.

```bash
python scripts/run_views.py --retriever dense --views 2a_hist --splits test --device cpu --out results/phase1a/bge
```

### 3c. BGE turn-only and history-questions views (Kaggle, or CPU)

`run_dense.py` skips any domain that already has a `DONE` marker, so write to a fresh directory and link the files into place:

```bash
python scripts/run_dense.py --data data/reteco_v1.1 --model BAAI/bge-base-en-v1.5 \
  --emb embeddings --out results/dense_test --splits test --domains <the 11 Track 2 domains> --device cuda
for d in results/dense_test/bge-base-en-v1.5/track2_recor/*/; do
  cp $d/run_2a*_test.trec results/dense/bge-base-en-v1.5/track2_recor/$(basename $d)/
done
```

### 3d. Frozen first stage, then the reranker and fusion

The reranker step runs on the Kaggle GPU; about 0.4 s per question on a T4.

```bash
python scripts/fuse_cv.py apply --config results/phase1a/first_stage/2a_fs.json --split test
python scripts/score_reranker.py --data data/reteco_v1.1 --split test \
  --cands results/phase1a/first_stage --model_dir <CHECKPOINT>/model --out results/test_2a
```

- **Submission run:** `results/test_2a/E/track2_recor/<domain>/run_2a_test.trec`, 1,000 documents per question.
- **Format check:** `external/RETECO/starter_kit/format_checker.py`.
- **Kaggle notebook:** `scripts/make_score_kernel.py` builds it for dev. For test, change the split and the candidate dataset; the model hash check stays.

### 3e. Fallback

- **If the leading system did not win on dev:** submit the official BM25 + history run, `run_views.py --retriever bm25 --official --views 2a_hist --splits test`.
- **If history is not provided at test time:** no validated Track 2a system exists for that condition.

### Not yet exercised

- No test file exists yet, so steps 3a–3d have been run on train and dev only.
- In Phase 1A the dense query encodings for dev were computed on Apple MPS, before the Kaggle-only GPU rule. CPU encoding is expected to be numerically near-identical; this has not been measured.
