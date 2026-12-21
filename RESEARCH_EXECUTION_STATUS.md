# Research execution status

Updated 21 December 2026. **Phase 1B is complete and stopped after its precondition gate**, waiting for review. Phase 1A was stopped at its gate, and its pull request (#1) is still open.

## Where things are

- **Branches:**
  - `research/reteco-phase1a` (PR #1);
  - `research/reteco-phase1b`, which stacks on Phase 1A and has its own PR.
  - `main` is untouched.
- **Data:** RETECO v1.1 at Hugging Face revision `c21e10b`. `data/reteco_v1.1` is a symlink to the verified copy.
- **Caches** (ignored by git): `embeddings/`, `indexes/bm25/`, `results/**/*.trec`, `results/phase1b/negatives/arms_2a_f*.jsonl` (rebuilt by `scripts/build_arms.py`; hashes in `arms_2a_stats.json`), and `results/phase1b/kaggle/`.
- **GPU:** Kaggle only, never the Mac's GPU.
  - Phase 1B used 0.56 GPU hours.
  - The weekly quota stands at 3.61 of 30 h and resets on 26 December.
- **OpenAI API:** not used. No key is configured.

## Strongest validated systems

| Track | System | Evidence |
|---|---|---|
| 1a | `P1A-T1A-FINAL` (hybrid + zero-shot reranker) | dev 0.2937, scored once (BM25 0.1147) |
| 1b | `P1A-T1B-FINAL` | dev 0.3067, scored once (BM25 0.1177) |
| 2a, dev | official BM25 + history | dev 0.4379; the Phase 1A first stage scored 0.4228 on dev, not significantly different |
| 2a, train out of fold | `P1B-T2A-DOMFUSE` domain-aware fusion | 0.5091, vs first stage +0.028 [0.018, 0.039]; never evaluated on dev |

## Phase 1B in one paragraph

The question was whether constraint-typed hard negatives help a Track 2a reranker beyond negatives of matched rank. That question was **not tested**. The pre-registered precondition failed: a reranker trained on standard hard negatives did not beat the first stage on fold 0 (MiniLM −0.032 [−0.082, +0.024]; bge-reranker-base −0.027). The diagnosis is that the reranker loses on later turns, where gold was already used earlier in the conversation and the first stage can read the whole conversation. Fused with the first stage, the trained reranker gains +0.07 to +0.10 on fold 0 (exploratory). Read `docs/phase1b/RESEARCH_VERDICT.md` first.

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

Next step, after review and approval: `docs/phase1b/NEXT_PHASE_RECOMMENDATION.md`, a five-fold run of bge-reranker-base Arm A fused with the first stage, about 1 Kaggle GPU hour.
