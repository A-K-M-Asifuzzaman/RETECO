# Phase 1C research contribution assessment

Each finding is labelled with the strength of evidence behind it. Nothing below rests on a literature search done in this phase, so no novelty is claimed.

## 1. Experimentally supported engineering improvement

**A trained cross-encoder fused with a conversation-history first stage improves Track 2a retrieval.**

- **Comparison set up:** the hypothesis came from fold 0. It was then frozen together with the analysis code and confirmed on four untouched folds.
- **Against domain-aware fusion:** +0.055 [+0.036, +0.074] nDCG@10.
- **Against the global first stage:** +0.087 [+0.069, +0.105].
- **Consistency:** positive in every fold.

Scope: Track 2a train, out of fold. Dev and test transfer is untested.

The method is standard: rerank the first stage's candidates, then fuse the two rankings with RRF. This is engineering evidence, not a new method.

## 2. Exploratory scientific observations (supported on held-out folds, subgroup intervals uncorrected)

**Complementarity.** The reranker alone loses to the first stage, by −0.032 on folds 1–4. Fused with it, the reranker adds +0.087. The two make different errors.

**The complementarity depends on conversation position and evidence type:**

- **First turns.** The reranker alone ties the first stage (0.337 vs 0.335), yet the fusion reaches 0.450 (+0.115). The two rankings disagree on which near-tied candidates to promote.
- **Gold already used earlier in the conversation.** The reranker alone is worse (−0.060), while the fusion is still better (+0.077 vs the first stage). The first stage reads the whole conversation, and the 512-token reranker has to drop older turns. Fusion keeps the first stage's access to them.
- **Only new gold.** The reranker alone is better (+0.088), and the fusion better still.

**Domain heterogeneity.** The gains concentrate in StackExchange-style domains (law, politics, drones, hardware, medical sciences). In BRIGHT-derived domains where BM25 + history is already strong, the reranker is weak and E trails domain-aware fusion.

## 3. Potentially novel contribution

**Not established.** A per-turn, per-evidence-type account of reranker–retriever complementarity in multi-turn retrieval would be a modest analysis contribution. Claiming it would need a literature check first, and confirmation on another split. Two Phase 1 assets would support it:

- the rank-matched negative-control methodology;
- the finding that near-miss "type" is mostly a proxy for rank.

## 4. Untested hypotheses (do not claim)

- E transfers to dev or to the hidden test set.
- Fusing the reranker with the domain-aware first stage (C) beats E. It is plausible given the four BRIGHT domains, but it would be a post hoc configuration.
- A longer-context reranker removes the deficit on reused-evidence topics.
- Constraint-typed negatives beat rank-matched negatives (Phase 1B: precondition failed, never run).

## Not revived

- Temporal TRACE: falsified in Phase 1A.
- Typed-negative A/B/C experiment: not run.
