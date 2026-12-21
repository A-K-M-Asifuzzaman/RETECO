# Kaggle execution

## Access

The Kaggle CLI is authenticated on the project Mac. Before this phase the weekly allowance was 30 GPU hours with none used; it resets on 26 December 2026.

## Phase 1A kernel

| Item | Value |
|---|---|
| Kernel | `asifzaman2743/reteco-p1a-rerank` (private) |
| Inputs | `asifzaman2743/reteco-code`, `asifzaman2743/reteco-p1a-cands` (both private) |
| Task | Rerank the top 100 candidates for 8,677 train and dev topics |
| Model | `BAAI/bge-reranker-v2-m3` at `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, fp16, 512 tokens |
| Accelerator | Two Tesla T4s, one process each |

The kernel downloads the dataset from Hugging Face at the pinned revision and stops if any SHA-256 differs. It writes reranked runs, raw scores and `run_meta.json`. It never computes a metric, so dev results cannot influence a decision made on Kaggle.

## Outcome of the 21 December run

- **Status:** finished with no failed shards.
- **Time:** 132 s of setup (dataset download and hash check), then 10809 s of reranking.
- **Memory:** peak 2809 MiB per GPU.
- **Quota:** Kaggle charged 3.05 of the 30 weekly GPU hours.
- **Software:** Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, sentence-transformers 6.1.0.
- **Code:** commit `c9b7f5a`.

Outputs are in `results/phase1a/rerank/`: reranked runs, raw scores and `run_meta.json`.

## Run it again

```bash
python scripts/make_rerank_kernel.py results/phase1a/first_stage 1a:1a_fs:query 1b:1b_fs:step_first 2a:2a_fs:history
git commit -am "..."                       # the packaged code records HEAD
bash scripts/package_for_kaggle.sh         # uploads reteco-code
kaggle datasets version -p dist/reteco-p1a-cands -m "candidates" --dir-mode tar
kaggle kernels push -p notebooks/kaggle/reteco-p1a-rerank
kaggle kernels status asifzaman2743/reteco-p1a-rerank
kaggle kernels output asifzaman2743/reteco-p1a-rerank -p /tmp/rr_out
bash scripts/finish_phase1a.sh train /tmp/rr_out
```

Wait for both datasets to report `ready` before pushing the kernel. To run it by hand, open the kernel on Kaggle, select **GPU T4 x2**, turn **Internet** on and choose **Save & Run All**.

## Lessons from earlier runs

- Kaggle flattens a dataset that contains a single folder. Locate inputs by content, not by folder name.
- Encoding the full corpus with a 0.6B model runs at about 24 documents per second on a T4. That is roughly 19 hours per model, so larger encoders belong on candidate pools.
- Resuming from a cancelled kernel does not mount its outputs.
