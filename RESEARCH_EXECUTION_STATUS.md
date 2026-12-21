# Research execution status

Updated 21 December 2026, at the end of Phase 1A. Phase 1A is stopped at its decision gate and waiting for review.

## Where things are

- **Branch:** `research/reteco-phase1a`, pushed. `main` is untouched.
- **Data:** RETECO v1.1 at Hugging Face revision `c21e10b`. `data/reteco_v1.1` is a symlink to the verified copy in `/Volumes/Asif ssd (mac)/Antu SIr paper/data/`. All SHA-256 hashes match.
- **Caches** (ignored by git):
  - `embeddings/` (symlink, BGE-base corpus embeddings tied to snapshot `a5beb1e`)
  - `indexes/bm25/` (1.4 GB)
  - `results/**/*.trec`
- **GPU:** Kaggle only, never the Mac's GPU. The quota resets on 26 December; 3.05 GPU hours were used this week.
- **OpenAI API:** not used. No key is configured.

## Phase 1A results (dev nDCG@10, scored once)

| Track | Official BM25 | Final system | Registry ID |
|---|---:|---:|---|
| 1a | 0.1147 | 0.2937 | `P1A-T1A-FINAL` |
| 1b | 0.1177 | 0.3067 | `P1A-T1B-FINAL` |
| 2a | 0.4379 | 0.4228 (not better) | `P1A-T2A-FINAL` |

Details are in `docs/phase1a/`. Read `RESEARCH_DECISION.md` first.

## Rules this project keeps

- Select on train folds only. Dev is scored once per frozen configuration.
- Document IDs never reach a model. Track 1 guidance is read only for fields released with the test questions. Track 2 history is the official `conversation_history`, verbatim.
- Every reported number is generated from `results/` by `scripts/phase1a_tables.py` or recorded in `experiments/registry.csv`.

## Resume

```bash
cd "/Volumes/ssd(mac)2/RETECO/RETECO" && git checkout research/reteco-phase1a && git pull
export JAVA_HOME=/opt/homebrew/opt/openjdk@25/libexec/openjdk.jdk/Contents/Home JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib
for t in tests/test_*.py; do .venv/bin/python $t; done
.venv/bin/python scripts/phase1a_tables.py
```

Next step, after review: `docs/phase1a/PHASE1B_RECOMMENDATION.md`. Change `scripts/train_reranker.py` (add the rank-matched arm, read history from the official field), mine negatives again, and generate a Kaggle kernel in the style of `scripts/make_rerank_kernel.py`.
