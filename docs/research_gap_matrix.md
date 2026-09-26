# Research Gap Matrix

**Legend:**
- ● = a core, evaluated component;
- ◐ = partial, implicit, or not evaluated as such;
- ○ = absent;
- "RI" = evaluated on reasoning-intensive data.

The matrix is built from the abstracts and papers summarized in `docs/literature_review.md`. Cells reflect what the paper *claims and evaluates*, not what it could be extended to.

| Method (venue) | Temporal reasoning | Conversation reasoning | Decomposition | Adaptive compute | Evidence coverage | Hard-negative handling | Cross-domain eval | Cost analysis | Main limitation for RETECO |
|---|---|---|---|---|---|---|---|---|---|
| TEMPO baselines (arXiv 2026) | ● RI (eval only) | ○ | ◐ given steps | ○ | ◐ TC metric only | ○ | ● 13 domains | ○ | benchmark, no method |
| RECOR baselines (Findings ACL 2026) | ○ | ● RI (eval only) | ◐ turns | ○ | ○ | ○ | ● 11 domains | ○ | strongest input is privileged reasoning |
| Difficulty-Gated Fusion (CIKM 2026) | ● RI (TEMPO) | ○ | ◐ reformulation views | ● QPP gate | ○ | ○ | ● leave-one-task-out | ◐ no rerank, cheap | no constraint modelling; oracle-selection gap 0.297→0.364 |
| Magnitude Mirage (EMNLP 2026) | ● RI (TEMPO) | ○ | ○ | ● abstention | ○ | ○ | ● 28 datasets | ● zero-cost | confidence only, no ranking improvement |
| DIVER (arXiv 2025) | ◐ evaluated on TEMPO | ◐ evaluated on RECOR | ◐ iterative expansion | ○ | ○ | ◐ synthetic training data | ● | ○ | fixed heavy pipeline |
| ReasonIR (arXiv 2025) | ◐ evaluated on TEMPO | ◐ evaluated on RECOR | ○ | ○ | ○ | ● synthetic near-miss negatives | ● BRIGHT | ◐ | 8B retriever; untyped negatives |
| ReasonEmbed / CRE-T1 / RTriever (2026) | ○ | ○ | ◐ aspects (RTriever) | ○ | ◐ multi-aspect gold (BRIGHT-Pro) | ● synthetic positive-conditioned negatives | ● | ◐ | synthetic negatives; no temporal or conversational constraints |
| Rank1 / Rank-R1 / Rank-K / ReasonRank (2025–26) | ○ | ○ | ○ | ◐ test-time compute | ○ | ◐ | ● BRIGHT | ◐ | expensive LLM reasoning per doc; "overthinking" evidence |
| Don't Overthink Reranking (2025) | ○ | ○ | ○ | ○ | ○ | ○ | ● | ○ | analysis: reasoning often hurts pointwise rerankers |
| Compute Allocation RIR (2026) | ○ | ○ | ◐ | ● stage budget | ○ | ○ | ◐ BRIGHT | ● | study only |
| Stage-aware decomposition (EMNLP-F 2026) | ○ | ○ | ● | ◐ stage choice | ◐ | ○ | ◐ 2 benchmarks | ○ | non-temporal multi-condition retrieval |
| LANCER (ECIR 2026) | ○ | ○ | ● sub-questions | ○ | ● nugget coverage | ○ | ◐ | ◐ LLM cost | report generation; LLM-only |
| GeoRAG (2026) | ○ | ○ | ● sub-queries | ○ | ● submodular | ○ | ● 6 QA sets | ○ | QA (EM) not ranking; unsupervised |
| AcuRank (NeurIPS 2025) | ○ | ○ | ○ | ● uncertainty | ○ | ○ | ● BEIR | ● | topical benchmarks |
| GAR / GAR-on-BRIGHT (2022/2026) | ○ | ○ | ○ | ● adaptive pool | ◐ | ○ | ● | ● | recall booster only |
| Adaptive-RAG / SeaKR / DRAGIN | ○ | ○ | ◐ multi-step | ● | ○ | ○ | ● QA | ◐ | QA answer accuracy, not ranking |
| TempRetriever (WSDM 2026) | ● timestamps | ○ | ○ | ○ | ○ | ◐ | ◐ 2 news QA sets | ○ | needs timestamps; fact-seeking |
| TSM / TMRL (2025/26) | ● explicit time specifiers | ○ | ○ | ○ | ○ | ○ | ● | ◐ TMRL efficiency | fact-seeking temporal QA |
| TPOUR (ICML 2026) | ● temporal preference | ○ | ○ | ○ | ○ | ● temporally misaligned docs as dispreferred | ● explicit and implicit | ◐ small model | unsupervised; simple temporal queries; retriever only |
| TEMPS (2026) | ● interval grounding | ○ | ○ | ○ | ○ | ○ | ● 3 benchmarks | ○ | anchored fact-seeking texts |
| TimelyRAG (2026) | ● version/time distance | ○ | ○ | ○ | ○ | ○ | ◐ new benchmark | ○ | amended-document setting |
| HAConvDR (Findings ACL 2024) | ○ | ● topical CIR | ○ | ○ | ○ | ● history-turn negatives | ◐ | ○ | topical CIR; pseudo labels |
| CLEAR (EMNLP-F 2026) | ○ | ● topical CIR | ○ | ○ | ○ | ● topical distractors via entailment | ● OOD CAsT | ○ | topical CIR; needs answers at training |
| ConvGQR / RetPO / ConvSearch-R1 / LLM4CS | ○ | ● rewriting | ○ | ○ | ○ | ○ | ● | ◐ | rewriting only; topical CIR |
| ChatR1 (ACL 2026) | ○ | ● RL search across turns | ◐ | ◐ | ○ | ○ | ● 5 CQA sets | ○ | answer-level QA; RL cost |
| Promptriever / FollowIR (2024–25) | ○ | ○ | ○ | ○ | ○ | ◐ instruction negatives | ● | ○ | generic instructions, not temporal/turn constraints |
| CausalNeg (KDD 2026) / SyNeg | ○ | ○ | ○ | ○ | ○ | ● synthetic, targeted | ● | ○ | synthetic-source shortcuts |
| NV-Retriever (2024), Hard Lessons (EMNLP-F 2025) | ○ | ○ | ○ | ○ | ○ | ● false-negative control | ● | ○ | generic |
| **Original TRACE-R (user brief)** | ● | ● | ● | ● | ● | ● | planned | planned | most modules pre-empted (rows above); huge ablation surface |
| **TRACE (proposed, `research_proposal_v1.md`)** | ● typed temporal constraints | ● typed turn constraints | ◐ requirements used at rerank only | ◐ QPP gate reused as a baseline plus a cost frontier | ◐ baseline aggregation for 1a | ● **real, constraint-typed near-misses + explicit constraint state** | ● leave-domain-out + cross-track | ● | see Reviewer #2 section of the proposal |

---

## Candidate research gaps (checked against the matrix)

Each gap is scored on the eight questions required by the brief:
1. What is new?
2. What is the closest work?
3. Why is it insufficient?
4. Can the effect be isolated?
5. Can an ablation prove its value?
6. Is it benchmark-specific or general?
7. Is it large enough for a journal?
8. What would falsify it?

### G1 — Constraint-typed near-miss discrimination with an explicit constraint state  **(selected, primary)**
1. **What is new.** Negatives are typed by *which constraint they violate*:
   - temporal period/anchor violation;
   - requirement violation (evidence for another step or aspect);
   - conversational-state violation (evidence for an earlier turn, or a mis-resolved referent);
   - topical-only near-miss.

   They are **mined from the real corpus with a false-negative guard**. The reranker is conditioned on a **deployable, structured constraint state** built from the input only. One formulation covers both temporal and conversational constraints.
2. **Closest work:** RTriever-Synth (positive-conditioned synthetic negatives), ReasonIR (synthetic unhelpful negatives), CausalNeg (targeted synthetic violations), HAConvDR (history-turn negatives), CLEAR (topical-distractor entailment distillation), TPOUR (temporal preference), Promptriever (instruction-conditioned relevance).
3. **Why these are insufficient:**
   - their negatives are synthetic or untyped, or restricted to one constraint type;
   - none conditions the scorer on an explicit constraint state *and* trains it against matching constraint-violating real documents;
   - none evaluates reasoning-intensive temporal and conversational constraints under one model;
   - CausalNeg shows synthetic negatives create shortcuts.
4. **Isolation:** yes, via equal-budget negative-mixture ablations (same base model, same number of negatives, same steps), and state vs no-state inputs.
5. **Ablation:** a 2×4 factorial (state on/off × negative type {random, BM25-hard, dense-hard, typed near-miss}), plus leave-one-type-out.
6. **Generality:** the typing needs only (a) requirement-level or turn-level supervision and (b) a constraint extractor, both of which exist in many settings. It is tested by cross-track transfer and leave-domain-out.
7. **Journal-sized?** Yes, *if* combined with G2 (diagnostics) and the efficiency analysis. Alone it is a solid conference paper.
8. **Falsification:**
   - typed near-miss training does not beat dense-mined hard negatives at equal budget (paired bootstrap on dev, 95% CI of Δ nDCG@10 includes 0) in **both** tracks; or
   - the state input yields no gain once negatives are controlled; or
   - gains vanish in leave-domain-out evaluation.

### G2 — A diagnostic decomposition of failure in reasoning-oriented retrieval  **(selected, supporting; also the fallback paper)**
1. **What is new.** Nested oracles:
   - pool oracle (need-level evidence found, siblings not distinguished);
   - sibling oracle;
   - near-miss intrusion rate: the share of top-10 false positives that are same-need near-misses, from a real-corpus proximity definition that does not rely on IDs.

   They are applied *across* retriever families and query formulations. Preliminary BM25 evidence: pool oracle 0.84; sibling confusion ≤ 8% of false positives; history shifts false positives from other-need to own-need near-misses (58% → 70% own-pool on StackExchange domains).
2. **Closest work:** Magnitude Mirage (confidence failure), TEMPO/RECOR analyses (by class and turn), Don't Overthink, Compute Allocation.
3. **Why these are insufficient:** none separates *pool recall* from *near-miss discrimination* from *sibling discrimination*.
4. **Isolation:** yes, since the oracles are exact given the qrels.
5. **Ablation:** not needed; this is analysis.
6. **Generality:** applies to any benchmark with requirement-level qrels.
7. **Journal-sized?** Not alone, but it is strong supporting material.
8. **Falsification:** if strong retrievers' false positives are *not* dominated by same-need near-misses, the premise of G1 is weakened and G1 is re-scoped. This is gate **DG-1** in the proposal.

### G3 — Privileged-annotation gap in conversational reasoning retrieval  (selected as an analysis; method component optional)
1. **What is new:**
   - quantify how much of RECOR's H+R gain comes from gold-derived `subquestion_reasoning`;
   - measure how much a *deployable* predictor of that specification (zero-shot LLM, and a small model distilled from the privileged training annotations) recovers.
2. **Closest work:** ConvGQR (answer generation as a target), RetPO (retriever-preference rewriting), CONQRR, ConvSearch-R1, TongSearch-QR (RL query reasoning).
3. **Why these are insufficient:** they are not evaluated on reasoning-intensive multi-turn data, and they do not measure the privileged-vs-deployable gap.
4. **Isolation:** yes. Compare oracle field, predicted field and no field, with the retriever held fixed.
5. **Ablation:** yes.
6. **Generality:** a general methodological point (benchmark construction artifacts).
7. **Journal-sized?** Not alone.
8. **Falsification:** if the deployable predictor recovers ≥ 90% of the oracle gain, the "gap" is uninteresting and is reported briefly.

**Caveat:** if the organizers provide `subquestion_reasoning` in test inputs, this becomes a journal-only analysis.

### G4 — Adaptive routing / multi-view gating  **(rejected as a contribution)**
The closest work, Difficulty-Gated Fusion (CIKM 2026), does this on TEMPO; AcuRank and Adaptive-RAG do it elsewhere. Kept only as a **baseline** and as the x-axis of the quality–cost frontier.

### G5 — Coverage-aware selection over temporal requirements  **(rejected as a headline; kept as a 1a component)**
LANCER, GeoRAG and xQuAD cover the method. The only new aspect is the temporal *requirement* instantiation, which is too thin for a claim. It is kept as an ablatable 1a aggregation step, because 1a gold is the union of requirement gold (79% coverage by steps).

### G6 — Sibling-contrastive requirement discrimination  **(rejected as a headline after the pool-oracle test)**
The pool oracle (0.84 on 1b and 2a) bounds sibling discrimination to about 16 points of headroom, and BM25 shows sibling confusion at only 1.2% (1b) and 7.9% (2a) of false positives. It stays as one negative *type* inside G1, so its contribution is measured rather than assumed.
