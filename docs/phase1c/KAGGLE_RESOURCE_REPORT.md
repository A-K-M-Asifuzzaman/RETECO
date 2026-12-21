# Phase 1C Kaggle resource report

## Approval and use

| Item | Value |
|---|---|
| Approved | up to 2 additional Kaggle GPU hours, folds 1–4 only |
| Used | **1.20 GPU hours** (quota 3.61 h before, 4.81 h after) |
| Weekly quota left | 25.19 of 30 h, resets 26 December 2026 |
| Budget guard | `--max_session_s 6900`: no unit may start unless it can finish in time; units still running at 6,900 s are killed. Not triggered |

Cumulative Kaggle GPU use:

| Phase | GPU hours |
|---|---:|
| Phase 1A | 3.05 |
| Phase 1B | 0.56 |
| Phase 1C | 1.20 |

## Session

- **Notebook:** `asifzaman2743/reteco-p1b-train`, version 3, on 2× Tesla T4.
- **Code:** commit `f6200db` (the frozen commit), Python 3.13.16, torch 2.11.0+cu130, transformers 5.17.0.
- **Verified at run time:** RETECO v1.1 against its SHA-256 manifest, and the four selection files against their SHA-256 hashes.
- **Time:** 4,294 s wall, of which 59 s was setup and 4,235 s the queue. Two units ran on each GPU. Peak `nvidia-smi` memory was 8,913 MiB on each GPU.

| Unit | GPU | Training groups | Steps | Training | Inference (topics × 100) | Unit wall | Peak memory (train / infer) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_A_f1 | 0 | 3,420 | 856 | 1,661 s | 406 s (439) | 2,101 s | 7,820 / 4,041 MiB |
| base_A_f2 | 1 | 3,459 | 866 | 1,568 s | 366 s (430) | 1,969 s | 7,810 / 4,041 MiB |
| base_A_f3 | 1 | 3,421 | 856 | 1,571 s | 344 s (403) | 1,931 s | 7,810 / 4,041 MiB |
| base_A_f4 | 0 | 3,554 | 890 | 1,755 s | 362 s (397) | 2,134 s | 7,820 / 4,041 MiB |

Inference throughput was about 108–125 query–passage pairs per second per T4 in fp16.

## Checkpoints (fp16 safetensors, 556,112,978 bytes each)

| Fold model | SHA-256 (first 16 characters) | Kept at |
|---|---|---|
| base_A_f0 | not saved (Phase 1B ran without `--save_model`) | scores only, in `results/phase1b/kaggle/probe/p1b/base_A_f0/` |
| base_A_f1 | `8e5053acacd75d95` | `results/phase1c/kaggle/p1b/base_A_f1/model/`, plus the Kaggle notebook output (version 3) |
| base_A_f2 | `1d2fa01d575186c0` | same pattern |
| base_A_f3 | `54ac3b7d8def11e4` | same pattern |
| base_A_f4 | `92aa9270a66c2775` | same pattern |

- **Full hashes:** `results/phase1c/checkpoints.json`.
- **Not in git:** checkpoints, raw scores and logs. They are kept on the local SSD (2.1 GB) and in the Kaggle notebook output.
- **In git:** metadata, per-topic metrics and registry entries (`P1C-T2A-RERANK-OOF`, `P1C-T2A-FUSION-OOF`).
