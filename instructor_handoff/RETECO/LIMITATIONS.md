# Limitations

## Evidence

1. **No hidden-test result exists.** The test labels were never accessed. Every number is on train (out of fold) or dev.
2. **Dev is not an untouched holdout.**
   - Phase 1A scored all subtracks on dev once.
   - Phase 1D scored Track 2a system E on dev once.
   - The Phase 1A dev look showed that the Track 2a first stage did not beat BM25 + history (−0.015 [−0.042, +0.010]). That result was known when system E was chosen. E's components were fixed on train folds, not on dev, but the decision to keep investing in Track 2a came after that look.
3. **The Track 2a design came from one exploratory fold.**
   - Fusing the reranker with the first stage was observed on fold 0 after the Phase 1B gate failed.
   - The four confirmatory folds (Phase 1C) and the dev evaluation (Phase 1D) test it, but the idea was not pre-registered before fold 0.
4. **One seed, one model size.** The reranker was trained once per fold with seed 20270101. Seed variance is unmeasured; across folds, E − C ranged from +0.027 to +0.086.
5. **Subgroup results are exploratory.** Per-domain, per-turn and per-evidence-type intervals are not corrected for multiplicity.
6. **The typed-negative question is open.** Phase 1B's precondition failed, so the A/B/C comparison was never run. It is neither proven nor disproven.

## System

7. **Depends on conversation history.** Track 2a system E reads the official `conversation_history` field. Its test-time availability is not yet confirmed by the organizers, and no validated system exists without it.
8. **A ranking gain, not a recall gain.** E re-orders the first stage's candidates, so its R@100 is the first stage's (about 0.91 on train). Gold passages outside the top 100 cannot be reached by the reranker.
9. **A 512-token reranker.** On topics whose gold evidence was already used earlier in the conversation, the reranker alone is weaker than the first stage. It has to drop older history; the first stage reads all of it.
10. **Weak domains.** In four BRIGHT-derived domains (earth_science, psychology, sustainable_living, robotics), E trailed domain-aware fusion on train, because BM25 + history is already strong there. Combining both was not tested: it would be a configuration chosen after seeing results.
11. **No novel method.** Hybrid retrieval, cross-encoder reranking with retriever-mined negatives, and RRF fusion of a reranker with its first stage are all documented in prior work (`docs/phase1d/LITERATURE_COMPARISON.md`).

## Process

12. **The literature check was focused, not systematic** (`docs/phase1d/LITERATURE_COMPARISON.md`).
13. **Dev query encoding device (Phase 1A).** Dense query embeddings for dev were computed on Apple MPS, before the Kaggle-only GPU rule was set. All model training and reranking ran on Kaggle.
14. **The paper is an instructor-review version.** It lacks a registered team name and the official task-paper citation, and it has not been reconciled with the earlier manuscript in `paper/main.tex`.
