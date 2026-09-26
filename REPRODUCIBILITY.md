# Reproducibility Record

## Data
- **Dataset:** RETECO v1.1, `DataScience-UIBK/RETECO-SemEval2027`, HF revision **`c21e10ba8aa60eaa201f60fc4604364469c5ec17`**.
- **Checksums:** SHA-256 of every file in `configs/manifest_v1.1.sha256` (213 files). The Kaggle notebooks refuse to run on a mismatch.
- **Folds:** `configs/folds_train_v1.json` (5-fold, grouped by query/conversation, domain-stratified, seed 20270101; train only).
- **Starter kit:** `DataScienceUIBK/RETECO` at commit `5616900`, cloned to `external/RETECO` (git-ignored).

## Local environment (measured 2026-09-26/27)

| Component | Version |
|---|---|
| Hardware | Apple M3 Pro, 11 cores, 18 GB RAM, no CUDA (MPS used for small local encodes) |
| OS | macOS 26.6.2 |
| Python | 3.12.6 (pyenv) + `.venv` |
| torch | 2.14.0 |
| transformers | 5.17.0 |
| sentence-transformers | 6.1.0 |
| gensim | 4.4.0 |
| pyserini | 2.4.0 |
| pytrec_eval | 0.5 |
| Java | OpenJDK 25.0.2 (Homebrew) |

- `requirements/local.lock` is a full `pip freeze`.
- `requirements/kaggle.txt` pins the packages installed on top of the Kaggle image. The image's torch and CUDA versions are logged per run into `run_meta.json`.

## Seeds
The global seed is 20270101 (folds, and Python/NumPy/PyTorch/CUDA seeding in the notebooks). Every trained configuration runs 3 seeds, listed in its `config.yaml`.

## Experiment tracking
- Each experiment has `experiments/<ID>/{config.yaml, metrics.json, run.log}` plus a row in `experiments/registry.csv`, written by `scripts/register_experiment.py`.
- Metrics are copied from the evaluator's JSON and never typed by hand.
- The `git_commit` column is the commit of the code that produced the run.

## Reproduction commands (so far)

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements/local.lock
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset \
   --revision c21e10ba8aa60eaa201f60fc4604364469c5ec17 --local-dir data/reteco_v1.1
(cd data/reteco_v1.1 && find . -type f -not -path "./.cache/*" | sort | xargs shasum -a 256) | diff - configs/manifest_v1.1.sha256
git clone https://github.com/DataScienceUIBK/RETECO external/RETECO && (cd external/RETECO && git checkout 5616900)
export JAVA_HOME=<jdk>; export JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib   # .so on Linux
# official BM25 baseline (exact reproduction of the published numbers)
(cd external/RETECO/starter_kit && python official_baseline.py --data ../../../data/reteco_v1.1 \
    --out ../../../results/baselines_official --splits train dev)
python scripts/evaluate_runs.py --data data/reteco_v1.1 --runs results/baselines_official --split dev \
    --out results/baselines_official/eval_dev.json
# diagnostics (train only)
python scripts/profile_data.py data/reteco_v1.1
python scripts/sibling_stats.py data/reteco_v1.1 train
python scripts/pool_oracle.py data/reteco_v1.1 train
python scripts/diagnose_fp.py data/reteco_v1.1 results/baselines_official
# BM25 query variants (a-priori fixed, no tuning)
python scripts/run_bm25_variants.py data/reteco_v1.1 results/bm25_variants
# tests
python tests/test_evaluation.py && python tests/test_stats.py && python tests/test_no_docid_leak.py
```

## Not yet reproducible (planned)
- Dense, reranker and TRACE runs: Kaggle notebooks in `notebooks/kaggle/`. The notebook header states the GPU, and each run records its duration, VRAM, RAM, parameter counts and GPU-hours.
