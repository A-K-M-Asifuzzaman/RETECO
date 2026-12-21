# Phase 1B Kaggle runs

All GPU work ran on Kaggle (2× Tesla T4), in the private notebook `asifzaman2743/reteco-p1b-train`.

## Inputs

| Input | Contents |
|---|---|
| `asifzaman2743/reteco-code` | the code, at the commit named in `GIT_COMMIT` |
| `asifzaman2743/reteco-p1b-inputs` | the A/B/C selection files and the out-of-fold first-stage top 100 |

## Integrity and isolation

- **Verified at run time.** RETECO v1.1 is downloaded at revision `c21e10b` and checked file by file against `configs/manifest_v1.1.sha256`. The five selection files are checked against their SHA-256 hashes in `arms_2a_stats.json`.
- **Pinned.** `transformers==5.17.0` and `pytrec_eval-terrier==0.5.11`. Torch comes from the Kaggle image (2.11.0+cu130, Python 3.13.16) and is logged.
- **No credentials** were uploaded. Both datasets are private.

## Sessions

| Version | Code | Units | Result | Wall time |
|---|---|---|---|---|
| v1 | `e2df89e` | 6 (fold-0 probe) | failed before training: the shared evaluator imports `pytrec_eval`, which the image lacks | 99 s |
| v2 | `0cd043c` | 6 (fold-0 probe) | complete: 6/6 units valid, 0 failed | 1,894 s (setup 79 s, queue 1,815 s) |

**GPU quota.** 3.05 h used before Phase 1B and 3.61 h after, so **Phase 1B used 0.56 GPU hours**. 26.39 of 30 hours remain until 26 December. The 10-hour Phase 1B budget was not approached.

## Per-unit cost (fold 0: 3,330 training groups; 444 held-out topics × 100 candidates = 44,400 pairs)

| Unit | GPU | Training (834 steps) | Inference | Peak memory (train / infer, torch) |
|---|---|---:|---:|---:|
| `base_A_f0` (bge-reranker-base, Arm A) | 0 | 1,422 s | 356 s (125 pairs/s) | 7,827 / 4,041 MiB |
| `mini_A_f0` (MiniLM-L6, Arm A) | 1 | 337 s | 102 s (435 pairs/s) | 2,203 / 646 MiB |
| `mini_A_legacy_f0` (Phase 1A input) | 1 | 436 s | 175 s | 2,203 / 646 MiB |
| `base_zs_f0` (zero-shot) | 1 | — | 375 s | — / 1,855 MiB |
| `mini_zs_f0` (zero-shot) | 1 | — | 101 s | — / 439 MiB |
| `mini_zs_legacy_f0` (zero-shot, Phase 1A input) | 1 | — | 176 s | — / 439 MiB |

`nvidia-smi` peaks for the whole session were 8,913 MiB on GPU 0 and 2,637 MiB on GPU 1.

## What was not run, and what it would cost

The five-fold A/B/C experiment was not launched because the pre-registered gate failed (see `CONTROLLED_RESULTS.md`). Its cost, estimated from the measured unit times, would have been:

| Backbone | Units | GPU time | Kaggle session on 2 GPUs |
|---|---:|---:|---:|
| MiniLM | 15 | about 2 h | about 1 h |
| bge-reranker-base | 15 | about 7.6 h | about 3.8 h |

## Artifacts

- **Downloaded** to `results/phase1b/kaggle/probe/` (not in git): per unit, the run files, raw scores (`scores.json.gz`), `train_log.jsonl` and `meta.json`, plus the session metadata and the notebook log.
- **Analysis** recomputes every run from the raw scores (`scripts/p1b_analyze.py`).
- **Model checkpoints** were not saved for the probe (`--save_model` off); the probe models are cheap to retrain from the pinned checkpoint and seed.
- **Resume.** `scripts/make_train_kernel.py UNITS.json --done results/phase1b/kaggle/<dir>/p1b` ships finished units, which the job then skips.
