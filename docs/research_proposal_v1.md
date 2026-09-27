# Research Proposal v1 — Decision Gate

*Written 2026-09-27, before any model training. Inputs:*
- `docs/reteco_task_analysis.md` (benchmark facts plus our measured diagnostics);
- `docs/literature_review.md`, `docs/research_gap_matrix.md` and `docs/related_work_taxonomy.md` (196 verified references).

**No experimental result in this document is claimed unless it was measured and registered in `experiments/registry.csv`.** Placeholders look like `[RESULT_…]`. Estimates are marked *(estimate)*.

---

## Title

**TRACE: Typed-constraint Reranking Against Confounder Evidence for Temporal and Conversational Reasoning-Oriented Retrieval**

The name is kept from the brief ("TRACE-R") but re-defined. The literature review showed that the brief's adaptive-router and multi-view parts are already published on TEMPO (§3.1).

---

## 1. Research problem

In RETECO, a passage is relevant only if it is **on topic *and* satisfies a latent constraint**:
- **Track 1:** its time scope matches a required period, and it serves a required step of the temporal reasoning plan.
- **Track 2:** it serves the *current* turn's information need once discourse dependencies are resolved against the history.

Both benchmarks deliberately populated their corpora with **near-misses**: documents mined with LLM-generated queries for "topically related but temporally incomplete" (TEMPO) or "topically related but unhelpful" (RECOR) content.

**Problem:** rank constraint-satisfying evidence above constraint-violating near-misses, deployably (using only the task input at test time) and efficiently, in both constraint families with one method.

## 2. Motivation (measured in this workspace, train split only)

1. **Finding the pool is the bottleneck, not telling siblings apart.** An oracle that retrieves a need's full evidence pool but cannot say which step or turn each document serves already reaches **0.840 (1b) and 0.839 (2a)** nDCG@10 (`scripts/pool_oracle.py`). The best published systems are around 0.32–0.41 (TEMPO) and 0.55 (RECOR). The headroom lies in separating the need's evidence from everything else, and sibling discrimination is worth at most about 16 points.
2. **False positives are non-gold, not sibling-gold.** BM25 top-10 false positives are 97–98% never-gold (Track 1) and 89% (Track 2+history). Sibling-requirement gold is only 1.2% (1b) and 7.9% (2a) (`scripts/diagnose_fp.py`).
3. **Better queries turn topical errors into near-miss errors.** In the StackExchange-sourced Track 2 domains (analysis only, using the published ID naming):
   - without history, 58% of never-gold false positives come from *other* conversations;
   - with history, **70% come from the conversation's own purpose-built near-miss pool**.
4. **Temporal violations are real but not trivially filterable.** 25.5% of dated false positives for dated queries have no year within ±5 of the query's years. Most do, so surface date filtering cannot solve the problem.
5. **The literature leaves one position open** (`research_gap_matrix.md`, G1):
   - routing and view gating on TEMPO (CIKM 2026), coverage selection (LANCER, GeoRAG), history-turn negatives (HAConvDR), distractor-aware conversational reranking (CLEAR) and synthetic near-miss negatives (ReasonIR, RTriever, CausalNeg) all exist;
   - **real, constraint-typed near-miss training with an explicit deployable constraint state, evaluated across temporal and conversational constraints, has not been studied.**

6. **Much of the history gain comes from the answers.** In the BM25 variant study (dev, registered, task analysis §6.6), previous *questions* alone give +0.105 nDCG@10 on 2a, and previous *answers* add the other +0.150 (about 59% of the history gain). Those answers were composed from gold-passage facts. **Consequence for RQ6:** the privileged-information analysis covers `subquestion_reasoning` *and* the answer text in the history. Every Track 2 result is reported with the history in two forms: questions+answers (official input) and questions only (a robustness setting in case test histories differ).

**Caveat:** items 2–4 come from BM25. **Decision gate DG-1 (§12) re-measures them for strong dense and reasoning retrievers before any training.**

## 3. Candidate architectures considered (the brief's "3 candidate methodologies")

### 3.1 Candidate A — TRACE-R as specified in the brief
Difficulty router → evidence state → adaptive decomposition → multi-view retrieval → temporal scoring → confounder negatives → reranker → coverage selection.

| Aspect | Assessment |
|---|---|
| Novelty | **Low as a whole.** The router plus multi-view fusion is Difficulty-Gated Fusion (CIKM 2026, on TEMPO). QPP confidence is covered by Magnitude Mirage (EMNLP 2026, on TEMPO). Coverage is covered by LANCER and GeoRAG, adaptive reranking by AcuRank and GAR, and stage-aware decomposition by EMNLP-F 2026. |
| Feasibility | Low–medium: ~10 modules, ~15 ablation arms × 3 sub-tracks, several LLM calls per query. |
| Compute | High *(estimate: >150 Kaggle GPU-h plus LLM API)*. |
| Failure modes | Gains cannot be attributed; reviewers will call it "a pipeline of known parts"; router gains are bounded (CIKM oracle 0.364 vs 0.297). |
| Verdict | **Rejected as the contribution.** Its parts are reused as *baselines* (gating, coverage, rewriting). |

### 3.2 Candidate B — PRISM: privileged evidence-state distillation
Learn a deployable predictor of the privileged annotations (RECOR `subquestion_reasoning` and relevance/irrelevance signals) from (history, turn). Use the predicted state for retrieval, and quantify the oracle-vs-deployable gap.

| Aspect | Assessment |
|---|---|
| Novelty | **Medium–low.** Privileged or gold-derived supervision for query reformulation exists (ConvGQR, RetPO, CONQRR, ConvSearch-R1, TongSearch-QR). What is new is the measurement on reasoning-intensive data. |
| Feasibility | High (a 1–3B generator, LoRA, about 2k training turns). **Track 2 only.** Track 1's annotations are query-only, so nothing is privileged there. |
| Compute | Medium *(estimate 15–25 GPU-h)*. |
| Failure modes | If organizers ship `subquestion_reasoning` in the test input, the SemEval value disappears. The gap might be small, which is uninteresting. |
| Verdict | **Demoted to an analysis (G3)** inside the main paper: oracle vs zero-shot-LLM vs distilled predictor, with the retriever held fixed. |

### 3.3 Candidate C — SibRank: sibling-contrastive requirement-conditioned ranking
Score documents per requirement (step or turn), trained with gold of sibling requirements as clean negatives, then aggregate requirements with coverage for 1a.

| Aspect | Assessment |
|---|---|
| Novelty | Medium: sibling gold as label-clean negatives is unexplored for temporal steps. HAConvDR is close for turns; LANCER is close for aggregation. |
| Feasibility | High. |
| **Pre-registered falsification test** | **Failed before implementation.** The pool oracle (0.84) bounds sibling discrimination to about 16 points, and BM25 sibling confusion is 1.2% / 7.9% of false positives. |
| Verdict | **Rejected as the headline**, kept as **one negative type** inside TRACE so its effect is measured, not assumed. |

### 3.4 Selected — Candidate D: TRACE (constraint-typed near-miss reranking)
This is the direction the evidence points to (§2). It is compact, and every part is independently ablatable.

---

## 4. Research questions

- **RQ1 (diagnosis).** For strong retrievers and query formulations on RETECO, how is top-10 error distributed between (a) missing the need-level evidence pool, (b) same-need constraint-violating near-misses, and (c) sibling-requirement confusion? How does this shift with history and LLM expansion?
- **RQ2 (training signal).** At an equal negative budget, does training a reranker on **real near-misses typed by the violated constraint** beat standard hard-negative training (query-proximal mined negatives with false-negative control)?
- **RQ3 (conditioning).** Does conditioning the reranker on an **explicit, deployable constraint state** improve over conditioning on the raw input? Does the benefit depend on the negatives (interaction with RQ2)?
- **RQ4 (generality).** Does one constraint-conditioned reranker trained on both tracks transfer across constraint types (temporal ↔ conversational) and to held-out domains?
- **RQ5 (efficiency).** Where does a small TRACE reranker sit on the nDCG@10 vs latency/cost frontier relative to LLM listwise and reasoning rerankers, and to difficulty-gated multi-view fusion?
- **RQ6 (privileged information, Track 2).** How much of the reasoning-augmented gain reported for RECOR depends on gold-derived annotations, and how much does a deployable predictor recover?

## 5. Hypotheses (with falsification criteria)

| ID | Hypothesis | Test | Falsified if |
|---|---|---|---|
| H1 | For the best first-stage configuration per track, **≥ 50% of top-10 false positives are same-need near-misses** (definition in §7.3) | exact counting on train; bootstrap CI | CI upper bound < 30% (then pool recall, not discrimination, is the problem → pivot, DG-1) |
| H2 | Typed near-miss mixture > query-hard negatives at equal budget | 5-fold grouped CV on train (selection), one frozen dev evaluation; paired cluster bootstrap | Δ nDCG@10 95% CI includes 0 in **both** tracks |
| H3 | State-conditioned input > raw input (same model, same negatives) | same | Δ CI includes 0 in both tracks |
| H4 | H3's gain is larger under typed negatives than under standard negatives (interaction) | 2×2 factorial; interaction contrast with bootstrap CI | interaction CI includes 0 (reported, not fatal) |
| H5 | The joint (both-track) model ≥ per-track models; cross-track zero-shot > base reranker; leave-domain-out keeps ≥ 70% of the in-domain gain | LODO over 24 domains | LODO keeps < 50% of the gain (then the claim is restricted to in-domain) |
| H6 | The TRACE reranker (≤ 0.6B) reaches ≥ 90% of the best LLM reranker's nDCG@10 at ≤ 20% of its latency | measured latency | reported as-is; not a core claim |

---

## 6. Method

### 6.1 Architecture

```
input x ──► [S] constraint-state constructor (deployable; from x only)
             σ(x) = ⟨ core need c, requirements R, constraints K, near-miss profile A ⟩
   │
   ├──► [1] first stage (not claimed): BM25 + best dense retriever on views {raw, state-rendered}
   │        (Track 2 also turn+history); RRF fusion; depth k ∈ {100,200,500}
   │        (baselines: difficulty-gated view fusion, GAR pool expansion)
   │
   ├──► [2] TRACE reranker  f_θ(σ, r, d)  ← the contribution
   │        cross-encoder, input "[NEED] c [REQ] r [TIME] K_T [CONTEXT] K_C [AVOID] A [DOC] d"
   │        trained with constraint-typed real near-misses + auxiliary constraint-type head
   │
   └──► [3] requirement aggregation (1a only; baseline-style, ablated): s(d) = α f(σ,∅,d) + (1−α)·softmax-pool_r f(σ,r,d)
            optional xQuAD-style greedy coverage over R
```

### 6.2 Constraint state σ(x), deployable by construction

| Field | Track 1 (1a / 1b) | Track 2 (2a / 2c) | Source at test time |
|---|---|---|---|
| core need c | HTML-stripped query summary | self-contained rewrite of the current turn | LLM from x only |
| requirements R | 1a: LLM plan steps (**same prompt as TEMPO App. B.2, which is query-only**); 1b: the supplied step | current sub-question (\|R\|=1); previous turns' questions as context | LLM from x / supplied |
| temporal constraints K_T | normalized anchors and intervals (rule extractor over HeidelTime/SUTime-style patterns + LLM normalization), intent class | (rarely non-empty) | extractor + LLM |
| context constraints K_C | — | resolved referents and entities, established claims from previous answers | LLM from history |
| near-miss profile A | a short description of topically similar but violating evidence (wrong period, other step) | related but unhelpful aspects already covered by earlier turns | LLM from x only |

- **Training labels for S.** Track 1 train queries already carry `query_guidance`, produced by GPT-4o from the query only, so they are *not* privileged. They serve as supervision and consistency checks for our state generator. Track 2 has no such non-privileged annotation. RECOR's `subquestion_reasoning_metadata` (target information, relevance/irrelevance signals) is privileged. It is used **only** in RQ6 and as an optional distillation target, never as test input.
- **State variants (ablation):** none / c only / c+R / c+R+K / full (c+R+K+A).

### 6.3 Mathematical formulation

**Notation**
- A need x has gold set G(x) ⊆ D and requirements R(x) = {r_1..r_m} with requirement gold G(x, r).
- Track 1: G(x) ⊇ ∪_r G(x, r) (measured: equality for 52% of queries, 79% coverage on average).
- A constraint is a predicate κ_j(x, d) ∈ {0,1}. Gold satisfies topicality τ(x, d) = 1 and all κ_j.

**Near-miss.** A near-miss is a non-gold d with high topical similarity to the gold evidence:

  prox(d | x) = max_{g ∈ G(x)} cos(e(d), e(g)),   NM(x) = { d ∉ G(x) : d ∈ P_k(x),  prox(d|x) ≥ ρ }

where P_k(x) is the first-stage pool and e(·) is a frozen encoder. The definition is **positive-proximal** (anchored on the evidence), as opposed to the usual **query-proximal** hard negative (anchored on sim(x, d)). It uses no document IDs.

**Calibration of ρ (added 2026-09-27 after a pilot).** Raw cosines are not comparable across encoders: with bge-base on iota, the near-miss share of false positives moved from 100% (ρ=0.6) to 12% (ρ=0.8). ρ is therefore set **per domain** as the p-th percentile (p ∈ {99, 99.9}) of the null distribution max_g cos(e(d_rand), e(g)) over random corpus documents d_rand. A near-miss is "closer to the need's evidence than 99% of random documents *of the same domain corpus*".
- **Pilot:** iota only, 7 train queries, bge-base (`scripts/diag_nearmiss.py`).
- **Result:** NMI@10(p99) = 0.17 (1a) and 0.16 (1b).
- **Interpretation:** far below H1's threshold. The corpus-level evidence (70% of false positives from the need's *own mined negative pool*, Track 2) and evidence-proximity are **different notions**: mined negatives are query-related without necessarily being close to the gold passages. DG-1 must measure both. If NMI(p99) stays low for strong retrievers while own-pool intrusion stays high, H1 is re-stated in terms of **query-conditioned near-misses** (non-gold documents ranked above gold by strong retrievers), and TEMP/SIB/CTX typing is applied to that set instead.

**Typed negatives.** The type t(d) ∈ 𝒯 is assigned to near-misses (first match wins):
- **TEMP:** year/interval constraints are extracted from d, K_T(x) ≠ ∅, and the intervals are disjoint (tolerance ±δ years).
- **SIB:** d ∈ G(x, r′) \ G(x, r) for a sibling r′ (1b, 2a).
- **CTX** (Track 2): d is top-ranked for the *unresolved* current turn or for a previous turn's query, but d ∉ G(x).
- **TOP:** any other near-miss (a topical near-miss with an unknown violation).

Controls: **QH** (query-proximal hard negatives, the standard) and **RND** (random).

**False-negative guard** (positive-aware, after NV-Retriever):
- drop d if s_T(x, d) > β · min_{g ∈ G(x)} s_T(x, g), where s_T is a zero-shot teacher reranker (β tuned on train folds from a grid of {0.9, 0.95, 1.0});
- audit 200 sampled near-misses with an LLM judge plus manual checking, and report the estimated false-negative rate.

**Reranker objective.** For a training instance (x, r) with positive d⁺ ∈ G(x, r) (or G(x) for need-level instances) and a negative group N = {d_1..d_n} drawn from the mixture π over 𝒯 ∪ {QH, RND}:

  L_rank = − log  exp(f_θ(σ,r,d⁺)/T) / [ exp(f_θ(σ,r,d⁺)/T) + Σ_{d∈N} exp(f_θ(σ,r,d)/T) ]      (LCE / InfoNCE)

  L_type = − Σ_{d ∈ {d⁺} ∪ N} log p_φ(t(d) | σ, r, d)    (auxiliary head over {POS} ∪ 𝒯 ∪ {QH, RND})

  L = L_rank + λ · L_type,   λ ∈ {0, 0.1, 0.3}  (λ=0 is the no-auxiliary ablation)

**Mixture budget.** n is fixed across arms (n = 15). The arms are:
- π_std = {QH: 1.0};
- π_typed = {TEMP/CTX, SIB, TOP, QH, RND} with proportions tuned on train folds;
- π_typed−t for leave-one-type-out ablations.

**Inference for 1a (aggregation):**

  s(d) = α · f_θ(σ, ∅, d) + (1 − α) · T_p log Σ_{r∈R} exp(f_θ(σ, r, d)/T_p)

This is a smooth max over requirements, with α and T_p tuned on train folds. The optional coverage selection is greedy: argmax_d s(d) + μ Σ_r w_r [1 − Π_{d′∈S}(1 − P(r|d′))] P(r|d), with P(r|d) = σ(f_θ(σ,r,d)) (xQuAD form).

**Final ranking.** The top-k pool is reranked; documents below the reranker depth keep first-stage order after it. Scores are strictly decreasing (tie-safe, see the task analysis §4).

---

## 7. Experimental protocol

### 7.1 Data usage
- **Train (Track 1: 1,211 queries / 2,762 steps; Track 2: 2,113 turns)**
  - 5-fold grouped CV, domain-stratified; folds group steps by query and turns by conversation;
  - all hyperparameters, negative mixtures and model selection are decided on out-of-fold train predictions;
  - the final models are retrained on the full train split with fixed hyperparameters.
- **Dev (519 queries / 1,214 steps / 858 turns):** each *frozen* configuration is evaluated once, and every dev look is logged. The paper reports the count of dev evaluations per method family.
- **Hidden test:** official submission only.
- **No document IDs, no privileged fields at inference** (task analysis §8).

### 7.2 Baselines (all re-run by us on v1.1 under identical scoring)

| Family | Systems |
|---|---|
| Sparse | official BM25 (reproduced exactly); BM25 on HTML-stripped queries; BM25+RM3; SPLADE-v3 or SPLADE++ (learned sparse; if encoding budget allows, otherwise on the candidate pool) |
| Dense | bge-base/large-en-v1.5, e5-large-v2, bge-m3, Qwen3-Embedding-0.6B / 4B / 8B, ReasonIR-8B, DIVER retriever, ReasonEmbed (if weights are released), Promptriever |
| Hybrid | RRF; min-max CombSUM; convex combination (weights tuned on train folds) |
| Query formulation | raw; stripped; TEMPO-style LLM reasoning expansion; HyDE; state-rendered. Track 2: turn, turn+history (official), sliding window w∈{1,2,3}, LLM rewrite (LLM4CS-style), predicted reasoning, **oracle `subquestion_reasoning` (labeled upper bound)** |
| Adaptive | difficulty-gated view fusion (re-implementation of CIKM 2026: QPP signature + small gate) |
| Pool expansion | GAR over a corpus kNN graph |
| Rerankers | zero-shot bge-reranker-v2-m3; Qwen3-Reranker-0.6B/4B; monoT5-3B; RankZephyr-7B (listwise); Rank1-7B (reasoning). **Fine-tuned with standard negatives (the key control)**; CLEAR-style entailment-distilled reranker (Track 2); instruction-conditioned reranking with the state rendered as an instruction (Promptriever/FollowIR-style) |
| Coverage (1a) | top-k; MMR; xQuAD over predicted requirements; LANCER-style LLM coverage (optional, cost permitting) |

### 7.3 Metrics
- **Official:** nDCG@10, reported three ways (domain-macro, topic-macro, and query-macro for 1b).
- **Also:** R@5/10/20/100, MRR, MAP@10, P@10.
- **Track 1:** TP@10, TR@10, TC@10 and nDCG|FC@10, as offline proxies (qrels as oracle, steps as periods). They are clearly labeled as non-comparable with TEMPO's judge-based numbers.
- **Track 2:** by turn depth (T1–T5+).
- **New diagnostics:**
  - near-miss intrusion NMI@10 = |{d ∈ top10 : d ∈ NM(x)}| / |{d ∈ top10 : d ∉ G(x)}|;
  - pool recall PR@k = |P_k(x) ∩ G(x)| / |G(x)|;
  - sibling confusion SC@10;
  - pool-oracle and sibling-oracle bounds.
- **Efficiency:** indexing time, index size, per-query latency per stage (p50/p95), GPU memory, peak RAM, tokens per query, API cost, and GPU-hours for training.

### 7.4 Ablations (each reported as Δ nDCG@10, Δ R@10, Δ MRR, Δ TC@10, Δ latency, Δ cost, with 95% CI)
1. Full TRACE.
2. **−typed negatives** (π_std).
3. **leave-one-type-out** (−TEMP, −SIB, −CTX, −TOP).
4. **−false-negative guard.**
5. **−state** (raw input).
6. **state field ablations** (c; c+R; c+R+K; full).
7. **−auxiliary type head** (λ=0).
8. **real vs synthetic typed negatives** (LLM-generated near-misses per type, CausalNeg contrast).
9. **−requirement aggregation (1a).**
10. **−coverage selection (1a).**
11. **first-stage variants:** sparse only, dense only, hybrid, hybrid + gating.
12. **no reranker.**
13. **fixed vs adaptive compute** (gate decides whether to call an LLM reranker; cost-frontier point only).
14. **per-track vs joint model.**
15. **LODO.**
16. **reranker size** (0.1B / 0.6B / 4B, only if smaller results justify scaling).

### 7.5 Statistical testing
- **Unit of analysis:** topic.
- **Clustered bootstrap (10,000 resamples) for paired differences.** It respects the nesting (steps within query for 1b; turns within conversation for 2a) and is stratified by domain when domain-macro is the target.
- **Also:** paired two-sided randomization tests (10,000 permutations) at the cluster level; **Holm–Bonferroni** within each ablation family; effect sizes as Δ with 95% CI and paired Cohen's d_z.
- **Seeds:** 3 per trained configuration. We report mean ± sd across seeds and test the seed-averaged run.
- **Assumptions stated in the paper:** topics are exchangeable within domain; the test population differs (new sources), so CIs on dev do not bound test performance.

### 7.6 Generalization and error analysis
- **Breakdowns:** by domain, temporal intent and reasoning class (guidance labels), number of temporal anchors, number of steps, query length, |G|, turn depth, and QPP-estimated difficulty.
- **Transfer:**
  - **LODO:** 24 folds, or 13+11 grouped into 6 domain groups to bound compute;
  - **cross-track:** train on Track 1 → test on Track 2, and the reverse.
- **Error taxonomy:** 300 manually inspected dev failures (stratified), labeled with the brief's categories:
  - temporal: wrong period, missing period, expression failure;
  - conversational: coreference, ellipsis, wrong turn, history overload, rewrite error;
  - retrieval: lexical mismatch, dense miss, reranker failure, near-miss confusion.

  Two annotators label a 100-item overlap, and κ is reported.

---

## 8. Dataset
RETECO v1.1 (`c21e10b…`), all 24 domains. Statistics are in the task analysis §3. No external retrieval corpora are used. External *models* are disclosed.

## 9. Training strategy (staged per the brief)

- **Stage A (done / CPU):** official BM25 reproduced; diagnostics.
- **Stage B (Kaggle):** dense encoding of all corpora with two small models (bge-base, Qwen3-Emb-0.6B), hybrid fusion, and **gate DG-1** (§12).
- **Stage C (Kaggle):**
  - zero-shot rerankers on the fused top-100/200;
  - negative mining and typing on train (frozen encoder and teacher);
  - false-negative audit.
- **Stage D (Kaggle):**
  - **pilot** (**gate DG-2**): a small cross-encoder (bge-reranker-base or MiniLM-L12) with 2 CV folds × {π_std, π_typed} × {raw, state}, 1 seed;
  - if DG-2 passes, the full factorial on a 0.6B reranker with 5 folds × 3 seeds.
- **Stage E (only if D justifies it):** scale the reranker (4B, LoRA), and joint vs per-track training, then LODO.

**Optimisation defaults** (tuned on folds within small grids):
- AdamW, lr {1e-5, 2e-5, 3e-5}, linear warmup 10%, 2–3 epochs;
- group size 16 (1 positive + 15 negatives), max length 512, fp16;
- gradient accumulation to an effective 64 groups; early stopping on out-of-fold nDCG@10.

## 10. Expected contributions (to be retained only if supported)
1. **Diagnostic decomposition** (pool / near-miss / sibling) of reasoning-oriented retrieval failure across retriever families on both RETECO tracks (RQ1). Useful regardless of the method outcome.
2. **Constraint-typed real near-miss training** with a positive-aware false-negative guard, and evidence on *which violation types* matter (RQ2, ablations 2–4 and 8).
3. **Explicit, deployable constraint state as reranker conditioning**, and its interaction with the training signal (RQ3, H4).
4. **Cross-constraint and cross-domain transfer** evidence, plus a quality–cost frontier against LLM rerankers and difficulty-gated fusion (RQ4–5).
5. *(Analysis)* **quantifying privileged-annotation dependence** in RECOR-style evaluation (RQ6).

## 11. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| DG-1: strong retrievers' errors are not near-miss dominated | medium | pivot to pool recall (retriever fine-tuning with typed negatives + GAR); contribution 1 still holds |
| Typed negatives ≈ standard hard negatives (H2 false) | medium | the paper becomes an analysis-led study (G2 + RQ5 + RQ6) with an honest negative result; still suitable for IP&M-type venues |
| False negatives among near-misses (unjudged relevant docs) | medium–high | positive-aware guard, LLM + manual audit, report estimated FN rate, sensitivity over β |
| State generation depends on a proprietary LLM | medium | primary: open model (Qwen-family 7B–8B instruct, via vLLM on Kaggle); API model only as a disclosed comparison |
| Hidden test = new sources → LLM knowledge-leakage gains don't transfer | medium | LODO; familiarity-stratified analysis; prefer trained components over LLM parametric knowledge |
| Compute overrun on Kaggle (30 GPU-h/week) | medium | staged gates; small models first; 4B/8B only on candidate pools |
| Organizers change data or IDs, or the test namespace | low–medium | pinned revision; opaque-ID policy; re-run pipeline scripts |
| Track 2 ID/label leakage exploited accidentally (e.g. via tokenization of IDs) | low | IDs never enter model inputs (enforced in the data loader, with a unit test) |

## 12. Decision gates

- **DG-0 (passed):** the official baseline is reproduced exactly (`T1A/T1B/T2A-BM25-*`).
- **DG-1 (after Stage B):** compute NMI@10 and PR@100 for the best hybrid first stage on train.
  - Proceed with TRACE-as-reranker if NMI@10 ≥ 0.5 and PR@100 ≥ 0.6.
  - If PR@100 < 0.6, move effort to first-stage recall first.
  - If NMI@10 < 0.3, drop the near-miss premise.
- **DG-1 result (2026-09-27): PASSED.**
  - **Setup:** first stage = RRF(BM25 variant, bge-base dense); train split; near-miss threshold calibrated per domain (proposal §6.3). Outputs in `results/diagnostics/dg1_*.json`.
  - **Results:**

    | Sub-track | NMI@10 (p99 / p99.9) | PR@100 | SC@10 | False positives |
    |---|---|---:|---:|---:|
    | 1a | 0.694 / 0.406 | 0.635 | 0.000 | 11,063 |
    | 1b | 0.693 / 0.431 | 0.718 | 0.035 | 26,098 |
    | 2a + history | 0.738 / 0.441 | 0.899 | 0.085 | 18,556 |
    | 2a + previous questions | 0.689 / 0.380 | 0.854 | 0.060 | 18,987 |

  - **Circularity check:** the near-miss measure was recomputed with an encoder *not* used for retrieval (Qwen3-Embedding-0.6B) on the 9 Track 1 domains where it was available. It gives 1a NMI 0.664 / 0.443, against 0.685 / 0.420 for bge on the same domains. The conclusion does not depend on the measuring encoder.
  - **Consequence:** H1 holds at p99 (≥ 0.5) for all sub-tracks, and pool recall is ≥ 0.6. Proceed with TRACE-as-reranker. Sibling confusion is confirmed as minor (≤ 8.5%).
- **DG-2 (after the pilot):** π_typed vs π_std must show Δ ≥ +1.0 nDCG@10 out-of-fold in at least one track, with a CI excluding 0. Otherwise, stop the method line and write up the analysis (fallback).
- **DG-3 (before scaling):** 4B or LLM-listwise rerankers are only trained or used if the 0.6B results leave ≥ 3 points of gap to the best zero-shot LLM reranker.

## 13. Compute requirements *(all estimates, to be replaced by measurements)*

| Stage | Where | Estimate |
|---|---|---|
| BM25 all domains, train+dev | local M3 Pro CPU | **measured: 26 min, 11.8 GB RAM** |
| Dense encoding, bge-base, 1.67M docs | Kaggle T4 (fp16) | 0.5–1.5 GPU-h *(estimate; local MPS measured at 70 docs/s ≈ 6.6 h)* |
| Dense encoding, Qwen3-Emb-0.6B | Kaggle T4 | 2–4 GPU-h *(estimate; local MPS 12 docs/s)* |
| 4B/8B embedders, candidate pools only (≤ ~0.5M unique docs) | Kaggle T4/P100 | 4–8 GPU-h each *(estimate)* |
| State generation, 7–8B open LLM, ~5.3k train/dev items + ~550 test | Kaggle T4 ×2, vLLM | 2–4 GPU-h *(estimate)* |
| Pilot reranker (DG-2) | Kaggle | 4–6 GPU-h |
| Full factorial, 0.6B, 5 folds × 3 seeds × ~6 arms (selection) + finals | Kaggle | 40–70 GPU-h over 2–3 weeks |
| LLM rerankers (zero-shot baselines) | Kaggle | 6–12 GPU-h |
| **Total to the SemEval deadline** | | **≈ 70–110 GPU-h** *(≈ 3–4 Kaggle weeks)* |

## 14. Publication strategy
- **SemEval-2027 system paper** (Feb 2027): the system, official test results, core ablations, and the diagnostic results that motivated it.
- **Journal paper** (after SemEval): substantially extended with the full factorial, LODO and cross-track transfer, the privileged-annotation analysis, the efficiency frontier, error analysis, and extended related work. It will cite the SemEval paper and follow the target journal's policy on prior workshop publication (to be checked per journal in `docs/journal_target_analysis.md` once results exist; quartile and indexing will be verified from current sources, not assumed).
- **Reporting to organizers:** the ID leakage, topic-ID collisions, aggregation ambiguity and test-input questions (task analysis §10). The user decides on and sends this communication.

---

## 15. Reviewer #2 attack (skeptical SIGIR/ACL/Q1 reviewer)

1. **"Hard negatives are 2020-era news."** RocketQA, ANCE, TAS-B and NV-Retriever already mine hard negatives; ReasonIR and RTriever already use "plausible but unhelpful" near-misses. The novelty is incremental.
2. **"Your near-miss definition is circular."** Positive-proximal negatives use gold at training time. Of course they are harder; that does not show better generalization.
3. **"False negatives."** Documents close to gold passages are exactly the ones most likely to be unjudged relevant. Your gains could come from teaching the model to down-rank relevant documents that happen to be unlabeled in this pooled benchmark.
4. **"Benchmark overfitting."** Both corpora were built by *LLM-mined* near-misses. Your typed negatives may learn the artifacts of GPT-4o negative mining (style, source sites), not constraint reasoning. This is CausalNeg's "source shortcut" in real clothing.
5. **"The temporal type is a regex."** Year-disjointness is a crude proxy; many TEMPO queries use relative anchors ("recently", "after the war"). Your TEMP type may be noise.
6. **"The state is just a query rewrite."** Rendering σ into the reranker input is instruction-conditioned reranking (Promptriever/FollowIR). Where is the novelty?
7. **"LLM dependence."** The state requires an LLM at test time. Your "small efficient reranker" story hides the LLM cost.
8. **"Diagnostics rest on BM25."** The motivating numbers (98% never-gold, 58→70% own-pool) come from BM25 and from ID naming in five domains. They may not hold for strong retrievers.
9. **"The ID-based analysis is itself leakage-adjacent."** Using ID patterns even for analysis undermines the no-leakage claim.
10. **"Small data."** About 4.8k training topics across 24 domains means per-domain signal is tiny, variance across seeds is high, and 3 seeds is not enough.
11. **"Dev is small and dominated by history."** 240 of 519 Track 1 dev queries come from one domain. Domain-macro vs topic-macro can flip conclusions.
12. **"Cross-track transfer is apples to oranges."** Temporal steps and conversational turns share nothing. A joint model may just average two tasks.
13. **"The comparison to SOTA is unfair."** DiVeR and ReasonIR numbers are on v1.0 full sets; your baselines on v1.1 splits are not comparable.
14. **"Coverage aggregation is xQuAD."** Nothing new in 1a.
15. **"No human evaluation of temporal alignment."** Offline TC@10 uses qrels as the oracle, so it is not a temporal metric.
16. **"Pool oracle is trivial."** Of course ranking the gold pool first gives a high score. The bound is uninformative without showing how far real systems are from pool recall.
17. **"Generation (2c) is ignored."** A RAG task paper that does not evaluate faithfulness is incomplete.
18. **"Significance theatre."** Many ablations × many metrics × 3 sub-tracks inflate false discoveries even with Holm; the effect sizes may be tiny.
19. **"Hidden test is new-source."** Everything is tuned on corpora whose near-miss style may differ in the test.
20. **"Efficiency claims ignore first-stage cost"** (4B/8B embedders, LLM state).

## 16. Revision addressing the strongest criticisms (incorporated into the plan above)

- **R1 (novelty; points 1, 6).** The claim is narrowed to **what is untested**:
  - (i) typing by *violated constraint* and measuring which types matter;
  - (ii) the **interaction** between explicit constraint conditioning and constraint-typed negatives (H4);
  - (iii) **cross-constraint transfer**.

  Promptriever-style instruction reranking and ReasonIR/RTriever-style *synthetic* near-misses are **included as baselines** (ablation 8 and the instruction-conditioned reranker). If typed real negatives do not beat them, we say so.
- **R2 (circularity and false negatives; points 2, 3).** Three measures:
  - near-miss mining uses gold only at *training* time, which is standard for any supervised negative mining; evaluation uses no gold proximity;
  - a positive-aware false-negative guard, plus a **200-item human-verified audit** of mined near-misses, with the estimated false-negative rate reported and a sensitivity analysis over β;
  - an added evaluation on **judged-only** rankings (condensed lists, Sakai-style) to show gains are not an artifact of unjudged documents.
- **R3 (artifact learning; point 4).** Two probes:
  - a **shortcut probe**: a classifier that must separate near-misses from gold *without* the query (document-only). If it performs well, artifacts exist, and we report TRACE's gain on the subset where the probe fails;
  - LODO and cross-track transfer as the main defense;
  - **real vs synthetic** typed negatives compared directly.
- **R4 (TEMP type quality; point 5).** TEMP typing uses the normalized interval extractor (explicit and relative expressions anchored to the query context via the LLM state), not only years. Its precision is measured on 150 manually labeled documents before use. If precision < 0.7, TEMP merges into TOP and the typing claim is restricted to SIB and CTX.
- **R5 (LLM cost; points 7, 20).** The state constructor is costed and reported in tokens/query and latency. A **no-LLM state** variant (rule-based extraction + turn+history concatenation) is included, and the Pareto frontier counts all stages.
- **R6 (diagnostics on BM25 / ID analysis; points 8, 9).** DG-1 recomputes the diagnostics for strong retrievers using the **ID-free near-miss definition** (§6.3). ID-based numbers are reported only as a cross-check in an appendix, never as a result the method depends on.
- **R7 (variance and aggregation; points 10, 11, 18).**
  - 3 seeds × 5-fold CV for selection; clustered bootstrap;
  - all three aggregations reported, with conclusions required to hold under domain-macro *and* topic-macro;
  - a pre-registered primary comparison per RQ (H2, H3 on nDCG@10 domain-macro), with everything else labeled exploratory.
- **R8 (fair comparison; point 13).** Every baseline in the main table is **re-run by us on v1.1 with identical scoring**. Published v1.0 numbers appear only in a separate "reported" column.
- **R9 (coverage; point 14).** Coverage aggregation is explicitly labeled an xQuAD/LANCER-style baseline component, and no novelty is claimed.
- **R10 (temporal metric; point 15).** Offline TC@10 is labeled a proxy. Where possible, we add an LLM-judge temporal relevance annotation on a stratified dev sample, using TEMPO's published judging prompts (App. C), validated against 100 manual labels.
- **R11 (2c; point 17).** After retrieval is frozen: a small grounded generator with top-5 evidence, citation mapping, and a faithfulness check. It is reported separately, as RETECO does, and is not claimed as a contribution.
- **R12 (new-source test; point 19).** LODO is the primary generalization estimate. Components whose gain disappears under LODO are removed from the SemEval submission even if they help in-domain.

---

## 17. Detailed experiment list (ordered; IDs follow `<TRACK>-<FAMILY>-<NNN>`)

| Order | ID family | What | Gate |
|---|---|---|---|
| 1 | `T*-BM25-*` | official BM25 (done) | DG-0 ✔ |
| 2 | `T*-BM25CLEAN-*` | BM25 with HTML-stripped queries; BM25+RM3 | — |
| 3 | `T*-DENSE-*` | bge-base, e5-large-v2, bge-m3, Qwen3-Emb-0.6B (full corpora, Kaggle) | — |
| 4 | `T*-HYB-*` | RRF / CombSUM / convex fusion | — |
| 5 | `T*-QF-*` | query formulations (LLM reasoning, HyDE, state-rendered; Track 2 rewrites, predicted/oracle reasoning) | — |
| 6 | `DIAG-*` | NMI@10, PR@k, SC@10, oracles on best first stages | **DG-1** |
| 7 | `T*-ZSRR-*` | zero-shot rerankers | — |
| 8 | `NEG-*` | near-miss mining, typing, FN audit | — |
| 9 | `T*-TRACEPILOT-*` | 2 folds × {std, typed} × {raw, state} | **DG-2** |
| 10 | `T*-TRACE-*` | full factorial, 5 folds × 3 seeds; ablations 2–10 | — |
| 11 | `T*-LLMRR-*`, `T*-GATE-*` | LLM listwise / reasoning rerankers; difficulty-gated fusion | **DG-3** |
| 12 | `X-LODO-*`, `X-XTRACK-*` | transfer | — |
| 13 | `T2C-*` | generation for 2c | — |

## 18. Repository implementation plan (minimal first; add modules only when an experiment needs them)

```
configs/                 one YAML per experiment family (pinned models + revisions)
src/reteco/
  data.py                loaders keyed by (domain, topic); strips/forbids doc ids in model inputs
  evaluation.py          ✔ official metrics, 3 aggregations, turn depth, temporal proxies
  stats.py               clustered paired bootstrap, randomization test, Holm
  retrieval/bm25.py      wraps the official implementation (identical scores)
  retrieval/dense.py     sentence-transformers encoder + FAISS flat IP index, sharded, resumable
  fusion.py              RRF / CombSUM / convex
  state.py               LLM prompts (TEMPO B.2-compatible) + rule temporal extractor
  temporal.py            expression → interval normalization
  negatives.py           QH / NM / TEMP / SIB / CTX mining + positive-aware guard
  rerank.py              cross-encoder train/infer (HF), group LCE loss + aux head
scripts/                 ✔ profile_data, sibling_stats, pool_oracle, diagnose_fp, evaluate_runs, register_experiment,
                         verify_refs; + encode_corpus, retrieve, mine_negatives, train_reranker, make_submission
notebooks/kaggle/        thin notebooks that pip-install this repo and call scripts/ (no logic in notebooks)
experiments/<ID>/        config.yaml, metrics.json, run.log ; experiments/registry.csv ✔
tests/                   ✔ test_evaluation.py ; + test_no_docid_leak.py, test_stats.py
paper/main.tex           skeleton with [RESULT_*] placeholders
```

## 19. Kaggle training plan

Each notebook (`notebooks/kaggle/<stage>.ipynb`) follows the same skeleton:
1. **Pinned install:** `pip install -r requirements/kaggle.lock` (exact versions of torch/transformers/sentence-transformers/faiss/pytrec_eval), and `pip install -e` of this repo at a specific commit (from a private Kaggle dataset snapshot of the repo or a private GitHub URL).
2. **Data:** RETECO v1.1 uploaded once as a **private Kaggle dataset** (CC BY-SA 4.0, attribution kept). The notebook verifies the revision by checking SHA-256 of `split_manifest.json` and per-domain file hashes against `data/manifest_v1.1.sha256` (to be generated locally).
3. **Seeds:** `random`, `numpy`, `torch` and `torch.cuda` seeded; cudnn deterministic flags set where supported. The seed is logged.
4. **Hardware log:** `nvidia-smi`, torch/CUDA versions, CPU/RAM, and the Kaggle image version → `run_meta.json`.
5. **Folds:** read from `configs/folds_train_v1.json` (generated locally once, grouped and stratified). Dev is never read in training notebooks; a separate evaluation notebook scores frozen checkpoints on dev.
6. **Training:** HF Trainer or a plain loop with fp16, gradient accumulation and early stopping on out-of-fold nDCG@10. Recorded: parameter counts (total and trainable), lr, optimizer, scheduler, batch, epochs.
7. **Checkpointing:** to `/kaggle/working/ckpt/` every N steps (keep the last 2 plus the best). On start, **resume from the latest checkpoint** found in the working directory or in an attached "previous output" dataset. This handles the 12 h session limit.
8. **Export:** `metrics.json`, `run.log`, run files, `run_meta.json` (GPU model, duration, peak VRAM via `torch.cuda.max_memory_allocated`, peak RAM via `psutil`). They are pulled back locally and registered with `scripts/register_experiment.py`.
9. **Budget:** Kaggle gives 30 GPU-h/week. Each stage has a budget line in the notebook header, and the actual GPU-hours are logged in the registry.

Large artifacts (indexes, embeddings, checkpoints) stay in Kaggle datasets or local disk, never in git (`.gitignore`).

---

## 20. Immediate next steps (authorized by the brief; no large training)
1. Build `data/manifest_v1.1.sha256` and grouped CV folds (`configs/folds_train_v1.json`).
2. Implement `data.py` with the doc-ID firewall, plus its unit test.
3. Implement `retrieval/dense.py` and prepare the Kaggle notebook for Stage B (bge-base, Qwen3-Emb-0.6B).
4. Run cheap local baselines: BM25 on HTML-stripped queries (1a/1b) and BM25+RM3 (pyserini).
5. Draft the organizer email (task analysis §10) for the user to review and send.
