# Ablations and error analysis

Every number links to a file under `results/` or a row of `experiments/registry.csv`. Subgroup results are exploratory, with intervals not corrected for multiplicity.

## 1. Track 1 component ablation (dev, Phase 1A, scored once)

| Subtrack | BM25 | First stage (hybrid) | + zero-shot reranker (final) | Reranker's own increment |
|---|---:|---:|---:|---|
| 1a | 0.1147 | 0.2745 | 0.2937 | +0.019 [+0.005, +0.035] |
| 1b | 0.1177 | 0.3051 | 0.3067 | +0.002 [−0.014, +0.016] |

- **What drives the gain:** almost all of it comes from hybrid first-stage retrieval.
- **Sources:**
  - registry rows `P1A-T1A-*` and `P1A-T1B-*`;
  - `results/phase1a/cmp_dev/{1a,1b}_final_vs_fs.json`.

## 2. Track 2a rerankers, zero-shot vs fine-tuned (train fold 0, 444 topics; first stage 0.4868)

| Reranker | Input packing | Alone | Δ vs first stage | Fused with first stage | Δ fused |
|---|---|---:|---|---:|---|
| MiniLM-L6, zero-shot | budgeted | 0.3155 | −0.171 [−0.216, −0.121] | 0.4079 | −0.079 |
| bge-reranker-base, zero-shot | budgeted | 0.1893 | −0.298 [−0.348, −0.239] | 0.3684 | −0.118 |
| MiniLM-L6, fine-tuned (arm A) | legacy | 0.4619 | −0.025 [−0.077, +0.032] | 0.5518 | +0.065 [+0.033, +0.098] |
| MiniLM-L6, fine-tuned (arm A) | budgeted | 0.4545 | −0.032 [−0.082, +0.024] | 0.5553 | +0.068 [+0.040, +0.100] |
| bge-reranker-base, fine-tuned (arm A) | budgeted | 0.4597 | −0.027 [−0.076, +0.029] | **0.5875** | **+0.101 [+0.071, +0.135]** |

Source: `results/phase1b/probe_results.json`.

- **Zero-shot rerankers are harmful** on this data, even after fusion.
- **Fine-tuning closes most of the gap, but not all.** No fine-tuned reranker beats the first stage on its own. This failed the Phase 1B precondition, so the typed-negative A/B/C experiment was not run.
- **Fused, every fine-tuned reranker helps.** The larger model helps most.
- **The history-packing fix is a correctness fix with no measured gain.** Legacy and budgeted packing are within noise for MiniLM (0.462 vs 0.455 alone; 0.552 vs 0.555 fused).

## 3. Five-fold fusion validation (train, out of fold; Phase 1C)

See `STATISTICAL_VALIDATION.md` for the tests. Per-fold nDCG@10 (`results/phase1c/fusion_validation.json`, `per_fold_descriptive`):

| Fold | A | B | C | D | E | E − C |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (exploratory) | 0.4315 | 0.4868 | 0.5022 | 0.4597 | 0.5875 | +0.085 |
| 1 | 0.4637 | 0.5066 | 0.5297 | 0.4865 | 0.6153 | +0.086 |
| 2 | 0.4737 | 0.4606 | 0.4976 | 0.4149 | 0.5324 | +0.035 |
| 3 | 0.4315 | 0.4770 | 0.5060 | 0.4150 | 0.5330 | +0.027 |
| 4 | 0.4713 | 0.4710 | 0.5122 | 0.4665 | 0.5790 | +0.067 |

## 4. Error analysis on train (folds 1–4)

**By turn depth** (from `docs/phase1c/FIVE_FOLD_RESULTS.md`):

| Turn | B | D | E | E − B |
|---|---:|---:|---:|---|
| 1 | 0.335 | 0.337 | 0.450 | +0.115 [+0.091, +0.140] |
| 3 | 0.525 | 0.448 | 0.582 | +0.058 [+0.028, +0.087] |
| 5+ | 0.538 | 0.512 | 0.638 | +0.100 [+0.062, +0.146] |

- **Where the reranker is weakest alone:** turns 3–4 (D − B −0.07 to −0.08).

**Evidence reuse:**
- When the gold was already used earlier in the conversation, the reranker alone is worse (−0.060), but fusion is still better than B (+0.077).
- When only new gold is needed, the reranker alone is better (+0.088).
- Interpretation: the 512-token reranker must drop older history, while the first stage reads all of it.

**Domain:**
- E gains most in StackExchange-style domains: law +0.135, politics +0.130, drones +0.119 over C.
- E trails C in four BRIGHT-derived domains (−0.005 to −0.048), where BM25 + history is already strong and the reranker is weak (0.37–0.49).

**Ranking vs recall:**
- E reorders B's top 100, so R@100 is unchanged (0.9066).
- Phase 1A bottleneck diagnosis (`results/phase1a/bottleneck_final.json`, key `2a.all`; train, 2,113 topics):
  - an oracle that perfectly re-orders the first stage's top 100 would score **0.919** nDCG@10, against 0.485 actual;
  - of the shortfall, **0.434 is ranking loss** and only **0.081 is recall loss** beyond rank 100.
- So Track 2a is limited mainly by ranking within reach, which is the error that reranking and fusion address.

## 5. Methodological negatives

| Idea | Test | Outcome | Source |
|---|---|---|---|
| TRACE temporal half: temporally typed near-miss negatives (Track 1) | perfect-knowledge upper bound on train | 0 possible gain; falsified as a lever, not used | `docs/phase1a/RESEARCH_DECISION.md` |
| Constraint-typed hard negatives (Track 2a) | precondition gate | gate failed, experiment not run, no claim | `docs/phase1b/RESEARCH_VERDICT.md` |
| Untyped near-miss negatives as a control | feasibility | infeasible (870 vs 5,910 candidates in the top ranks); replaced by a rank-matched draw | `docs/phase1b/NEGATIVE_MATCHING_VALIDATION.md` |
| Near-miss "type" as a signal | rank-matched control | type is largely a proxy for rank | `docs/phase1b/` |

## 6. Development set (Phase 1D single evaluation; exploratory subgroups)

Full tables are in `BASELINE_VS_FINAL_RESULTS.md`; the source is `results/phase1d/dev_eval.json`.

**Component ablation on dev (nDCG@10):**

| System | Score |
|---|---:|
| A: BM25 + history | 0.4379 |
| B: first stage | 0.4228 |
| D: reranker alone | 0.4657 |
| E: B + D fused | **0.5514** |

- Fusion adds +0.086 over the reranker alone and +0.129 over the first stage.

**What replicated from train:**
- E is best overall and best at every turn depth.
- Turn 1 shows the largest gain over A (+0.205).
- On gold-reuse turns, fusion beats both inputs: E 0.625 vs B 0.493 and D 0.527.
- E is weakest relative to BM25 + history in BRIGHT-derived domains: psychology −0.052, earth_science −0.013, sustainable_living +0.003.

**What did not replicate:**
- On dev, the reranker alone beats the first stage (+0.043; descriptive). Out of fold it lost by −0.032.
- Possible reasons, none tested:
  - training on all folds (25% more data);
  - a dev-specific weakness of the first stage, which already trailed BM25 + history on dev in Phase 1A.

**Ranking vs recall on dev:**
- E's R@100 equals B's (0.9092).
- R@10 rises from 0.5834 (B) to 0.7194 (E).

## 7. Generation ablations (train folds, proxy scores)

| Change | Status | Outcome | Source |
|---|---|---|---|
| Generator model (three finalists) | done, folds 1–4 | Granite-4.2-8B first on both judges | `docs/phase2b/SELECTION_REPORT.md` |
| Passages: gold or System E's top 5 | pilot, fold 0, post hoc | unsupported sentences 0.312 → 0.533 | `results/phase2c/exploratory.json` |
| Prompt: with or without an abstention instruction | pilot, fold 0 | lower judge scores, hedging | `docs/phase2c/PILOT_REPORT.md` |
| Closed book, no passages | **not run** | no result | planned in `docs/phase2c/EXECUTION_PLAN.md` |
| Plain prompt, citation prompt, question rewriting | **not run** | no result | planned in Phase 2B |

**Where the evidence is missing** (System E's top 5, folds 1–4, out of fold):
- All gold passages are present for 48.8% of turns, some for 26.4%, none for 24.8%.
- "None" is most common at turn 1 (39.4%) and in hardware (39.4%) and robotics (33.3%). It is least common from turn 5 on (16.4%) and in politics (15.6%).

**How the abstention answers fail** (AI reading of 120 answers, made without knowing gold coverage; not a human annotation):
- 73 answered, 22 declined, 9 partly answered, 16 could not be classified.
- The typical failure is an answer that is given and then withdrawn: "Yes, …", followed by "the passages do not confirm …".
- Many answers add a remark about a side detail that was not asked for.
