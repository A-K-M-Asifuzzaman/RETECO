# Compute Log (GPU-hours are Kaggle T4 session hours as reported by the kernels)

| Date | Kernel | Purpose | Outcome | GPU-h |
|---|---|---|---|---:|
| 2026-09-27 | reteco-stage-b-dense v1 | bge-base + Qwen3-0.6B encode/retrieve, all domains | bge complete (outputs recovered); Qwen3 9/24 domains; cancelled at 12 h limit | ~12.0 |
| 2026-09-27 | reteco-stage-b-bge v1 | bge-base rerun with forced fp16 (timing check) | complete; **fp16 gave no speed-up** (135–162 vs ~200 docs/s fp32) | 2.41 |
| 2026-09-28 | reteco-stage-b-qwen3 v1 | Qwen3-0.6B remaining domains, resume from dense v1 | **resume failed** (source output not mounted; re-encoded 10 T1 domains); stopped by deadline guard | 10.97 |
| | | | **Week total** | **~25.4** |

The December phases are listed by phase. Hours are Kaggle session hours. Where a quota reading was taken before and after a session (Phases 1A, 1B and the 2C pilot), charged hours are given.

| Date | Phase | Purpose | GPU-h |
|---|---|---|---:|
| December 2026 | 1A–1D | reranking, fold training, final model, dev scoring | 5.48 |
| December 2026 | 2B | generator probes (0.89, 1.19), screening (4.48), failed judge session (0.34), load test (0.74), design-fold judging (4.94), generation on folds 1–4 (6.11), judging on folds 1–4 (6.53) | 25.22 |
| 2026-12-26 | 2C | pilot, fold 0, B and BA | 1.30 |
| | | **Project total, with September** | **~57.4** |

## Lessons (actions taken)
1. The initial fp32 hypothesis was wrong. Measured T4 throughput is ~150–200 docs/s for bge-base and ~23–25 docs/s for Qwen3-0.6B regardless of dtype. Full-corpus encoding with ≥0.5B embedders is not affordable on the free tier. Larger embedders are used **only on candidate pools** (proposal §13).
2. Resume across kernels is not reliable when the source kernel was cancelled. The generator now **asserts** that the resume source is found before spending GPU time.
3. Qwen3-Embedding-0.6B (10 Track 1 domains) is worse than bge-base on 1a (dev 0.187 vs 0.258, same domains) and mixed on 1b (0.313 vs 0.258). Full-corpus Qwen3 is dropped; the partial runs are kept as an exploratory baseline (`results/dense/Qwen3-Embedding-0.6B_partial`).
4. Next GPU work waits for the weekly quota reset. Until then, CPU/MPS work continues: negative mining and the DG-2 pilot with a 22M cross-encoder on the M3 Pro.
