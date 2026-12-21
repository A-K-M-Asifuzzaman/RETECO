# Research execution status

Updated 21 December 2026. **Phase 1C is complete: its gate passed, and it stopped before any dev evaluation.** Phase 1A (PR #1) and Phase 1B (PR #2) are still open; nothing has been merged.

## Where things are

- **Branches:**
  - `research/reteco-phase1a` (PR #1);
  - `research/reteco-phase1b`, which stacks on Phase 1A (PR #2);
  - `research/reteco-phase1c`, which stacks on Phase 1B and has its own PR.
  - `main` is untouched.
- **Data:** RETECO v1.1 at Hugging Face revision `c21e10b`. `data/reteco_v1.1` is a symlink to the verified copy.
- **Caches** (ignored by git): `embeddings/`, `indexes/bm25/`, `results/**/*.trec`, `results/phase1b/negatives/arms_2a_f*.jsonl` (rebuilt by `scripts/build_arms.py`; hashes in `arms_2a_stats.json`), and `results/phase1b/kaggle/`.
- **GPU:** Kaggle only, never the Mac's GPU.
  - Phase 1B used 0.56 GPU hours, Phase 1C 1.20.
  - The weekly quota stands at 4.81 of 30 h and resets on 26 December.
  - The four Phase 1C fold checkpoints are in `results/phase1c/kaggle/` (not in git) and in the Kaggle notebook output.
- **OpenAI API:** not used. No key is configured.

## Strongest validated systems

| Track | System | Evidence |
|---|---|---|
| 1a | `P1A-T1A-FINAL` (hybrid + zero-shot reranker) | dev 0.2937, scored once (BM25 0.1147) |
| 1b | `P1A-T1B-FINAL` | dev 0.3067, scored once (BM25 0.1177) |
| 2a, dev | official BM25 + history | dev 0.4379; the Phase 1A first stage scored 0.4228 on dev, not significantly different |
| 2a, train out of fold | **`P1C-T2A-FUSION-OOF`: first stage + trained bge-reranker-base, RRF** | 0.5708 over five folds; confirmatory folds 1–4 +0.055 [0.036, 0.074] over domain-aware fusion (`P1B-T2A-DOMFUSE`, 0.5091); not yet on dev |

## Phases 1B and 1C in brief

- **Phase 1B:** the typed-negative hypothesis was not tested, because a reranker trained on standard hard negatives did not beat the first stage on its own.
- **Phase 1C:** a pre-registered five-fold check confirmed the exploratory finding that fusing that reranker with the first stage helps. Read `docs/phase1c/INSTRUCTOR_SUMMARY.md` first, then `docs/phase1c/FINAL_RETECO_RECOMMENDATION.md`.

## Rules this project keeps

- Select on train folds only. Dev is scored once per frozen configuration.
- Document IDs never reach a model. Track 1 guidance is read only for fields released with the test questions. Track 2 history is the official `conversation_history`, verbatim.
- Every reported number is generated from `results/` by `scripts/phase1a_tables.py` or recorded in `experiments/registry.csv`.

## Resume

```bash
cd "/Volumes/ssd(mac)2/RETECO/RETECO" && git checkout research/reteco-phase1b && git pull
export JAVA_HOME=/opt/homebrew/opt/openjdk@25/libexec/openjdk.jdk/Contents/Home JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib
.venv/bin/python scripts/p1b_first_stage_oof.py && .venv/bin/python scripts/build_arms.py   # rebuild the ignored inputs
for t in tests/test_*.py; do .venv/bin/python $t; done
.venv/bin/python scripts/p1b_analyze.py probe results/phase1b/kaggle/probe/p1b   # needs the Kaggle outputs
```

To re-run the Phase 1C analysis (needs the Kaggle outputs):

```bash
.venv/bin/python scripts/p1c_analyze.py --units results/phase1b/kaggle/probe/p1b results/phase1c/kaggle/p1b
```

Next step, after approval: retrain the Track 2a reranker on all train data, then run one pre-registered dev evaluation of the fused system (`docs/phase1c/FINAL_RETECO_RECOMMENDATION.md`).
