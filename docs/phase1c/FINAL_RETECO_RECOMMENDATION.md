# Final RETECO recommendation (after Phase 1C)

## Track systems to carry forward

| Track | System | Evidence | Status |
|---|---|---|---|
| 1a | `P1A-T1A-FINAL`: BM25 + BGE hybrid (weights by train CV) + zero-shot bge-reranker-v2-m3, fused | dev 0.2937 vs BM25 0.1147 (+0.179 [0.143, 0.215]); train out-of-fold 0.2439 | frozen in Phase 1A; dev seen once |
| 1b | `P1A-T1B-FINAL` | dev 0.3067 vs BM25 0.1177 (+0.189 [0.151, 0.226]); train out-of-fold 0.2738 | frozen in Phase 1A; dev seen once |
| 2a | **E: frozen first stage + trained bge-reranker-base (arm A), equal-weight RRF** (`P1C-T2A-FUSION-OOF`) | train out of fold 0.5708; confirmatory folds 1–4: +0.055 over domain-aware fusion and +0.087 over the global first stage | Phase 1C gate **PASS**; **not yet evaluated on dev** |
| 2a fallback | official BM25 + conversation history | dev 0.4379, the only Track 2a system with a dev measurement that is not worse than the baseline | dev-validated in Phase 1A |

## What freezing E still requires

1. **A model for unseen data.** The five fold models were each trained on 80% of train. Pick one rule before any dev look:
   - **(a) recommended:** retrain once on all train topics with the identical settings, about 0.6 GPU hours;
   - **(b):** average the scores of the five fold models.
2. **The dev candidate pool.** It already exists from Phase 1A: the frozen first stage applied to dev with the global weights.
3. **One labelled dev look.** It would be the second look at dev; Phase 1A's was the first. It needs your approval.

## Next action

After approval, freeze rule (a), retrain the Track 2a reranker on all train, and run one pre-registered dev evaluation of E against BM25 + history and against the first stage.

Then stop RETECO experimentation and move to BLP.

## Blockers you can clear

- Rotate the old Kaggle key that appears in the archive's unpushed history.
- Register the team.
- Ask the organizers whether Track 2 test turns include `conversation_history`. E depends on it.
- Ask how Track 2 topic IDs are namespaced.
