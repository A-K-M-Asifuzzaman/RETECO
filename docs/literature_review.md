# Literature Review — Reasoning-Oriented Retrieval under Temporal and Conversational Constraints

*Snapshot: 2026-09-26.*

- **Scope and verification.** 196 verified references (`references/papers.bib`; per-area listing in `docs/verified_bibliography.md`). Every cited work was verified against Crossref, ACL Anthology or arXiv (script `scripts/verify_refs.py`).
- **Discovery.** Candidates came from 30 arXiv API queries (`references/arxiv_discovery.json`, 335 hits, 2023–2026) plus targeted web searches. For the ~70 closest works, abstracts were fetched verbatim (`references/abs_batch*.jsonl`) and summaries below are grounded in them. For TEMPO and RECOR the full papers were read.
- **Grounding of numbers.** A "key result" is quoted only when it appears in a source we read. Otherwise the entry says *"not extracted"*.
- **Withdrawn preprints** (e.g. arXiv:2601.04618) are excluded.

---

## 1. Landscape in one page

1. **Reasoning-intensive retrieval (RIR) became its own subfield in 2024–2026**, driven by BRIGHT. Three families dominate:
   - (i) *reasoning retrievers* trained on synthetic reasoning queries with synthetic near-miss negatives: ReasonIR, RaDeR, DIVER, ReasonEmbed, CRE-T1, RTriever;
   - (ii) *LLM query reasoning/expansion*: BRIGHT's CoT expansion, TongSearch-QR, and TEMPO's own LLM-reasoning variants;
   - (iii) *reasoning rerankers*: Rank1, Rank-R1, Rank-K, ReasonRank, JudgeRank, LimRank.

   A 2026 ACL survey (Wei et al.) organizes the area. Counter-evidence exists too: *Don't "Overthink" Passage Reranking* finds explicit reasoning often does not help pointwise rerankers, and *Compute Allocation for RIR Agents* finds compute is best spent on reranking rather than expansion.
2. **Temporal IR** moved from recency/timestamp methods (Li & Croft 2003; Metzler et al. 2009; Kanhabua & Nørvåg 2010; Campos et al. survey 2014) to **time-aware dense retrieval** (TempRetriever, TSM model merging, TMRL Matryoshka, TPOUR preference optimisation, TEMPS Gaussian interval embeddings, TimelyRAG). **All of these evaluate on fact-seeking temporal QA with explicit time specifiers** (ArchivalQA, ChroniclingAmericaQA, TempRAGEval, TS-Retriever). **TEMPO is the only benchmark combining temporal grounding with reasoning-intensive retrieval**, and methods evaluated on it are few: the TEMPO baselines, Difficulty-Gated Fusion (CIKM 2026) and Magnitude Mirage (EMNLP 2026).
3. **Conversational retrieval** is mature for *topical* benchmarks (CAsT, QReCC, TopiOCQA, iKAT, MTRAG, CORAL). Main families:
   - query rewriting: CANARD, T5-CQR, LLM4CS, ConvGQR, RetPO, ConvSearch-R1;
   - conversational dense retrieval: ConvDR, CQE, COTED, HAConvDR, ChatRetriever, ConvMix, QRACDR, ContextualRetriever;
   - answerability-oriented reranking: CLEAR (EMNLP-F 2026).

   **RECOR is the only reasoning-intensive multi-turn benchmark.** Its strongest published configurations use `subquestion_reasoning`, a field generated with gold access (see `docs/reteco_task_analysis.md` §7).
4. **Adaptive computation** is crowded:
   - retrieval-or-not and complexity routing: Adaptive-RAG, SKR, SeaKR, DRAGIN, MBA-RAG;
   - LLM routing: FrugalGPT, RouteLLM;
   - cascades and early exit;
   - adaptive reranking: GAR, AcuRank;
   - QPP-based confidence: Clarity, NQC, and QPP for conversational search.

   **On TEMPO specifically**, per-query difficulty-gated fusion of reasoning views (Holdcroft, Abdallah & Jatowt, CIKM 2026) and QPP-based confidence (Magnitude Mirage, EMNLP 2026) already exist.
5. **Coverage / set-based selection**:
   - classic: MMR, IA-Select, xQuAD, PM2, α-nDCG, DPPs, submodular summarization;
   - recent RAG versions: LANCER (sub-question nugget coverage reranking, ECIR 2026), GeoRAG (demand-coverage via submodular facility location, 2026), MAP-Law (coverage-driven retrieval control).
6. **Hard negatives** matter and are fragile:
   - classic mining and distillation: RocketQA, STAR/ADORE, TAS-B, Margin-MSE;
   - false-negative handling: NV-Retriever positive-aware mining; Cai et al. 2022; *Hard Negatives, Hard Lessons* (EMNLP-F 2025);
   - LLM synthesis: SyNeg, and CausalNeg, which shows *naively synthesised negatives hurt* through "source-dependent shortcuts";
   - positive-conditioned synthetic negatives: RTriever-Synth / BRIGHT-Pro.

**Take-away for our design.** Adaptive routing, multi-view fusion, coverage-aware selection and generic near-miss negatives each already have strong 2025–2026 prior art. **None of them is a defensible headline contribution on its own for RETECO.** See §4 and `docs/research_gap_matrix.md` for what remains open.

---

## 2. Closest works — detailed records

Legend for **Differs?** (relative to the recommended direction TRACE, *Typed-constraint Reranking Against Confounder Evidence*, `docs/research_proposal_v1.md`):
- **✔** our contribution is clearly distinct;
- **≈** partial overlap, and the distinction must be argued;
- **✘** our idea would be a re-implementation, so we do not claim it.

### 2.1 Benchmarks underlying RETECO

**TEMPO** — Abdallah, Ali, Abdul-Mageed, Jatowt. arXiv:2601.09523 (2026).
- **Task:** temporal reasoning-intensive retrieval (query→docs; query→step→docs).
- **Data:** 1,730 Stack Exchange queries (about 300 words), 13 domains, 1.65M docs. Hard negatives were mined with GPT-4o "topically related but temporally incomplete" queries. Query annotations come from GPT-4o on the query only; passage time scopes from GPT-4o.
- **Metrics:** nDCG@10, plus LLM-judged TP/TR/TC@10 and nDCG|FC@10.
- **Key results (read):**
  - BM25 10.8, BGE 22.0, E5-Mistral 30.4, SFR 30.0, DiVeR 32.0 (TC@10 71.4%).
  - ReasonIR goes from 27.3 to 41.0 with GPT-4o reasoning expansion, and to 35.3 with "Normalized" temporal-intent tags.
  - Stripping temporal signals costs 2.2 points on average.
  - Step-wise: Query+Step 26.4 vs Query+All 25.9 vs Step-Only 14.6.
  - RAG with retrieved docs is *worse* than no retrieval (77.3 vs 75.6 DiVeR); oracle scores 80.5.
- **Limitation:** evaluation only, with no method proposed; LLM-judge temporal metrics.
- **Relevance:** Track 1 source.

**RECOR** — Ali, Abdallah, Agarwal, Patel, Jatowt. Findings of ACL 2026, doi:10.18653/v1/2026.findings-acl.129.
- **Task:** reasoning-intensive multi-turn conversational retrieval and generation. 707 conversations, 2,971 turns, 11 domains (6 from BRIGHT, 5 new from Stack Exchange).
- **Construction:** a Decomposition-and-Verification pipeline that generates per-turn "retrieval reasoning" explaining each *selected* document's relevance.
- **Key results (read):**
  - Average nDCG@10: Base .236 → QR .322 → Reasoning .393 → History .440 → H+R .479.
  - DIVER .347 → .545 (Hist) → .584 (H+R).
  - About 63% of queries reach ≥0.8 nDCG@10 for the best configuration; 6.3% are persistent failures.
  - Retrieval–generation correlation r=.42.
- **Limitation:** the "Reasoning" input is the privileged `subquestion_reasoning` field (verified in `experiments/retrieval/ablation_eval.py`).
- **Relevance:** Track 2 source.

**BRIGHT** — Su et al., arXiv:2407.12883 (ICLR 2025).
- **Data:** 1,384 real-world reasoning-intensive queries, 12 domains.
- **Key result:** RECOR's summary of BRIGHT is 59.0 → 18.3 nDCG@10 for a strong retriever, with up to +12.2 from CoT query reasoning (quoted in RECOR §2). Not re-extracted from BRIGHT itself.
- **Relevance:** six Track 2 domains are BRIGHT-derived.

**BRIGHT-Pro / RTriever-4B** — Zhao et al., ACL 2026 (arXiv:2605.04018).
- Multi-aspect gold evidence and agentic evaluation for RIR.
- RTriever-Synth creates *aspect-decomposed complementary positives and positive-conditioned hard negatives*; used for a LoRA fine-tune of Qwen3-Embedding-4B.
- **Differs? ≈.** Closest to our "requirement-level evidence" and "near-miss negative" ideas. Differences:
  - theirs are **synthetic** and aspect-generic, ours are **mined from the real corpus** and typed by violated constraint (period, requirement, turn);
  - we condition the scorer on an explicit constraint state;
  - we address temporal and conversational constraints.

### 2.2 Adaptive computation / confidence on TEMPO (most direct threats to the original TRACE-R)

**Difficulty-Gated Fusion of Reasoning Views for Temporal Retrieval** — Holdcroft, Abdallah, Jatowt. CIKM 2026 (arXiv:2608.08940).
- **Method:** expand the query into reformulation views; read an 8-d QPP signature (softmax entropy, score gaps, dispersion) per view; a ~1k-parameter gate outputs per-query view weights, trained leave-one-task-out.
- **Key result:** improves all six retrievers on TEMPO, with best 0.297/0.303 nDCG@10. Per-query oracle view selection reaches 0.364.
- **Differs? ✘ for original TRACE-R Modules 1 and 6** (difficulty router plus multi-view fusion): this *is* that idea on the same benchmark. We will use it as a **baseline**, not a contribution.

**The Magnitude Mirage** — Holdcroft, Abdallah, Jatowt. EMNLP 2026 (arXiv:2609.15578).
- Raw similarity magnitude fails as confidence on logical and temporal reasoning (BEIR, BRIGHT, TEMPO). Score-distribution QPP (score gap, LSMV) improves abstention AUROC by up to 0.16.
- **Differs? ≈.** It motivates our premise (neural retrievers score constraint-violating documents highly) but addresses abstention, not training or reranking. We cite it as motivation and reuse its QPP features for the difficulty analysis.

**Are LLM-Based Retrievers Worth Their Cost?** — Abdallah, Holdcroft, Ali, Jatowt. SIGIR 2026 (arXiv:2604.03676).
- Efficiency, robustness and confidence on BRIGHT for 14 retrievers. Reasoning augmentation gives diminishing returns for top retrievers, and confidence calibration is weak.
- **Relevance:** efficiency protocol template. **Differs? ✔** (study, not method).

**Compute Allocation for RIR Agents** — Apparaju & Gupta, arXiv:2603.14635.
- On BRIGHT with Gemini 2.5: reranking benefits from stronger models (+7.5 nDCG@10) and deeper pools (+21% from k=10 to 100). Query expansion saturates (+1.1), and thinking helps little.
- **Relevance:** supports putting our effort into the reranking stage.

**AcuRank** — Yoon et al., NeurIPS 2025 (arXiv:2505.18512). Uncertainty-aware adaptive listwise reranking (TrueSkill); better accuracy/efficiency trade-offs on TREC-DL and BEIR. **Differs? ✘** for "adaptive reranking depth"; used as related work.

**GAR** — MacAvaney et al., CIKM 2022, and **Reproducing Adaptive Reranking for RIR** — Rathee et al., arXiv:2604.27577. Corpus-graph adaptive reranking addresses bounded recall; it boosts BRIGHT effectiveness at low overhead. **Relevance:** a cheap recall booster we should test for the pool-recall bottleneck.

**Adaptive-RAG** (Jeong et al., NAACL 2024); **SKR / SeaKR / DRAGIN / FLARE / Self-RAG / MBA-RAG.** These decide whether and how much to retrieve by question complexity or model self-knowledge. **Differs? ✘** for "difficulty-routed pipelines" generically.

### 2.3 Temporal IR methods

**TempRetriever** — Abdallah et al., arXiv:2502.21024 (WSDM 2026 per the RETECO proposal). DPR extension embedding the query date and document timestamp; ArchivalQA, ChroniclingAmericaQA. **Limitation:** needs timestamps, and targets fact-seeking questions. **Differs? ✔** (TEMPO passages have no timestamps).

**TSM** — Han et al., KnowFM 2025 workshop (arXiv:2507.06782). Specialist retrievers per time specifier are merged to avoid forgetting on non-temporal queries. **Differs? ✔.**

**TMRL** — Huynh et al., EMNLP 2026 (arXiv:2601.05549). A temporal subspace inside Matryoshka embeddings. **Differs? ✔.**

**TPOUR / TRPO** — Kim et al., ICML 2026 (arXiv:2606.17664).
- Preference optimisation favouring temporally aligned documents, without timestamps.
- Key result: +4.04 nDCG@5 on explicit and +4.98 on implicit temporal queries over Qwen3-Embedding-8B, with a 72.7× smaller Contriever.
- **Differs? ≈.** Also contrasts temporally misaligned vs aligned documents, but it is unsupervised, uses simple fact-seeking temporal queries, targets the retriever not the reranker, and has no conversational counterpart.

**TEMPS** — Hassani et al., arXiv:2609.28048 (23 Sep 2026).
- Resolves temporal expressions to intervals, moment-matches them to Gaussians, and trains an anchor-conditioned temporal branch fused with a frozen semantic retriever.
- Key result: TS-Retriever R@1 19.92 → 25.39.
- **Differs? ≈.** An explicit temporal-alignment score, which is a strong *temporal feature* baseline for us (interval grounding), but on anchored fact-seeking texts.

**TimelyRAG** — Nam et al., arXiv:2609.11572. Temporal distance ranking for overlapping-evolving (amended) documents; up to +28.6% nDCG@10. **Differs? ✔.**

**MRAG / TempRAGEval** — Siyue et al., arXiv:2412.15540. A training-free modular retrieval framework for time-sensitive QA, with temporal perturbations. **Differs? ✔.**

**BiTimeBERT** (Wang, Jatowt, Yoshikawa, SIGIR 2023); **Time Masking / TempoBERT** (Rosin et al., WSDM 2022); **TempLAMA** (Dhingra et al., TACL 2022); **Temporal Blind Spots in LLMs** (Wallat et al., WSDM 2024): temporal representation learning and LLM temporal knowledge. Background.

**Temporal expression tooling:** HeidelTime (Strötgen & Gertz, SemEval 2010), SUTime (Chang & Manning, LREC 2012), TempEval-3 (UzZaman et al., SemEval 2013). Candidate extractors for the temporal-constraint slots.

**Surveys:** Campos et al., ACM CSUR 2014 (temporal IR); Piryani et al., arXiv:2505.20243 (temporal QA).

### 2.4 Conversational retrieval methods

**HAConvDR** — Mo et al., Findings ACL 2024 (arXiv:2401.16659).
- Context-denoised reformulation, plus *automatic mining of supervision signals based on the actual impact of historical turns*, including hard negatives from historical turns' retrieved results.
- **Differs? ≈.** "Other-turn negatives" already exist in conversational dense retrieval; we therefore **do not claim** conversation-confounder negatives as new. What we add: typing them jointly with temporal-constraint negatives in one scorer, and measuring (via the pool oracle) how much they can matter at all.

**CLEAR** — Qin et al., Findings EMNLP 2026 (arXiv:2609.03482).
- Entailment distillation into a cross-encoder so the reranker separates answer-supporting passages from *topical distractors*, plus abductive recall.
- Datasets: TopiOCQA, QReCC, CAsT.
- **Differs? ≈.** The same "topical near-miss" problem on topical conversational QA, using answer entailment as the teacher. We use explicit constraint state and constraint-typed negatives, cover temporal constraints, and work on reasoning-intensive data. **A mandatory baseline** (entailment-distilled reranker).

**ConvGQR** (Mo et al., ACL 2023): generates the potential answer alongside the rewrite. **RetPO** (Yoon et al., Findings NAACL 2025): rewriter aligned to retriever preferences. **ConvSearch-R1** (Zhu et al., EMNLP 2025): RL-trained rewriter with rank-incentive reward. **LLM4CS** (Mao et al., Findings EMNLP 2023): multiple rewrites and hypothetical responses aggregated.
- **Differs? ✘** for "trained conversational query rewriting". These are *baselines* for the state constructor, and RetPO/ConvGQR show that gold-derived (privileged) supervision for rewriting is established.

**ChatRetriever** (Mao et al., EMNLP 2024); **ContextualRetriever** (Yang et al., EMNLP 2025); **QRACDR** (Mo et al., CIKM 2024); **ConvMix** (Mo et al., AAAI 2026); **CONVERSER**; **ZeCo**; **COTED**; **ConvDR**; **CQE**: conversational dense retrievers. Background and optional baselines.

**ChatR1** (Lupart, Aliannejadi, Kanoulas, ACL 2026): RL-interleaved search and reasoning across turns with an intent-aware reward. Relevant to the agentic direction; not our focus.

**Benchmarks:** QReCC, CAsT 2019, TREC iKAT 2023, TopiOCQA, MTRAG (TACL 2025), CORAL. **Survey:** Mo et al., "A Survey of Conversational Search" (2024/2025).

### 2.5 Reasoning retrievers and rerankers

**ReasonIR** — Shao et al., arXiv:2504.20595.
- Synthetic data pipeline: *for each document, a challenging query plus a plausibly related but ultimately unhelpful hard negative*.
- Key result: ReasonIR-8B scores 29.9 nDCG@10 on BRIGHT (36.9 with reranker).
- **Differs? ≈.** Generic synthetic near-miss negatives; ours are real, typed by constraint, and target the reranker.

**DIVER** — Long/Sun et al., arXiv:2508.07995. A four-stage pipeline (document cleaning, iterative LLM query expansion, a retriever fine-tuned on synthetic medical and math data, reranking). Best TEMPO (32.0) and RECOR (.545/.584) baseline. **A strong baseline to reproduce.**

**ReasonEmbed** (Chen et al., ACL 2026): ReMixer synthesis plus Redapter reasoning-intensity weighting; 38.1 nDCG@10 on BRIGHT (Qwen3-8B). **CRE-T1** (arXiv:2603.17387): generative-reasoning embedding. **RaDeR** (EMNLP 2025). **SmallReason-ColBERT** (arXiv:2609.29652). Candidate first-stage retrievers.

**Rerankers.** Each is a baseline family, not our contribution:
- Rank1 (CoLM 2025): R1-distilled test-time-compute reranker.
- Rank-R1 (SIGIR 2026): RL with only relevance labels.
- Rank-K: listwise with reasoning, +23% over RankZephyr on BM25 lists.
- ReasonRank (ACL 2026): synthetic reasoning data plus SFT/RL listwise.
- JudgeRank: query analysis, then document analysis, then judgment.
- LimRank, DeAR, InsertRank.
- RankGPT, RankVicuna, RankZephyr, FIRST, Setwise, PRP.
- RankT5, monoT5, monoBERT.

**Don't "Overthink" Passage Reranking** (Jedidi et al., 2025): under identical training, standard pointwise rerankers beat reasoning rerankers, and disabling reasoning helps. **Implication:** our reranker should be a fine-tuned non-reasoning cross-encoder first; add reasoning only if ablations justify it.

### 2.6 Query expansion, rewriting and decomposition

- **HyDE** (Gao et al., ACL 2023); **Query2doc** (Wang et al., EMNLP 2023; BM25 +3–15% on MS MARCO/TREC DL); **Query expansion by prompting LLMs** (Jagerman et al., 2023); **Step-Back** (ICLR 2024; TimeQA +27%); **Least-to-Most**; **Rewrite-Retrieve-Read** (EMNLP 2023); **CSQE**; **GRF**; **TongSearch-QR** (RL-trained small query reasoners on BRIGHT).
- **Cautions.**
  - *Hypothetical Documents or Knowledge Leakage?* (Findings ACL 2025): HyDE gains concentrate where generated text is entailed by gold evidence, so the LLM's parametric knowledge leaks in.
  - *LLM-based QE fails for unfamiliar and ambiguous queries* (2025).
  - Implication for the new-source hidden test: gains from LLM knowledge may not transfer. We will report expansion gains stratified by an LLM-familiarity proxy.
- **When Should Queries Be Decomposed?** (Findings EMNLP 2026, arXiv:2606.08577): decomposition *hurts* first-stage retrieval (semantic dilution) and *helps* reranking (fine-grained constraint verification). **This directly shapes TRACE:** requirements go to the reranker, and the monolithic query stays in first-stage retrieval (with requirement views only as additional fused views, ablated).
- **PruneRAG** (confidence-guided decomposition trees), **Query Decomposition for RAG: exploration–exploitation** (2025). Background.

### 2.7 Coverage and set selection

- **Classic:** MMR (Carbonell & Goldstein, SIGIR 1998; the verified record in `papers.bib` is its 2017 ACM reprint), IA-Select (Agrawal et al., WSDM 2009), xQuAD (Santos et al., WWW 2010), PM2 (Dang & Croft, SIGIR 2012), α-nDCG (Clarke et al., SIGIR 2008), DPPs (Kulesza & Taskar 2012), submodular summarization (Lin & Bilmes, ACL 2011), Nemhauser et al. (1978) greedy bound, SetRank, Set-Encoder.
- **LANCER** (Ju et al., ECIR 2026): an LLM predicts sub-questions, then which documents answer them, then reranks for nugget coverage. It raises α-nDCG, and sub-question generation matters most in oracle analysis. **Differs? ✘/≈** for "coverage-aware selection over generated sub-requirements". On 1a we treat requirement-coverage aggregation as an **xQuAD/LANCER-style baseline component**, not a claimed novelty.
- **GeoRAG** (arXiv:2606.29328): demand-weighted facility location with a (1−1/e) guarantee; +6.5–7.5 EM on six QA sets over top-k truncation. **Differs? ✘** for submodular coverage.
- **Temporal diversification** (Berberich & Bedathur 2013) could not be verified and is not cited.

### 2.8 Hard negatives and data quality

- **Mining:** RocketQA (NAACL 2021, denoised hard negatives), STAR/ADORE (SIGIR 2021), TAS-B (SIGIR 2021), Margin-MSE cross-architecture distillation, SPLADE++ (SIGIR 2022).
- **NV-Retriever** (2024): positive-aware mining, using the positive score as an anchor to remove false negatives. **Adopted** as our false-negative guard.
- **Hard Negatives or False Negatives** (Cai et al., CIKM 2022); **Hard Negatives, Hard Lessons** (Thakur et al., Findings EMNLP 2025: pruning 8 of 15 BGE datasets gives +1.0 BEIR, and LLM relabeling of false negatives gives +0.7–1.4); **Contrastive Confidence Regularization** (2024).
- **SyNeg** (2024); **CausalNeg / When Hard Negatives Hurt** (KDD 2026): naive LLM-synthesised negatives degrade training through a *generative-discriminative gap* and *source-dependent shortcuts*. **This supports our choice of real, corpus-mined near-misses over synthetic ones**, and gives a testable contrast (real vs synthetic typed negatives).

### 2.9 Instruction-following retrieval

**Promptriever** (+14.3 p-MRR / +3.1 nDCG on FollowIR) and **FollowIR** (Weller et al.) make relevance conditional on a natural-language instruction, including exclusions. **Differs? ≈.** Our evidence state can be rendered as an instruction ("…only passages about 2017–2019; not about …"), so instruction-trained retrievers and rerankers are **natural baselines** for "state-conditioned scoring".

### 2.10 Evaluation methodology

- Smucker, Allan & Carterette (CIKM 2007): paired randomization and bootstrap tests.
- Urbano et al. (SIGIR 2019): type I, II and III errors in IR significance testing.
- Sakai (SIGIR Forum 2014): statistical reform.
- Fuhr (SIGIR Forum 2017): common mistakes.
- pytrec_eval (SIGIR 2018).
- LLM-as-judge (Zheng et al., NeurIPS 2023).
- ALCE citations (Gao et al., EMNLP 2023); FActScore (EMNLP 2023); Lost in the Middle (TACL 2024).

---

## 3. What prior work collectively establishes (and what it does not)

| Claim | Status | Evidence |
|---|---|---|
| LLM reasoning expansion strongly helps reasoning retrievers on TEMPO | **established** | TEMPO Fig. 8 (ReasonIR 27.3→41.0) |
| History is the dominant signal on RECOR | **established** | RECOR Tab. 3/4 and our BM25 reproduction |
| Per-query view gating by QPP helps on TEMPO | **established** | Difficulty-Gated Fusion (CIKM 2026) |
| Decomposition helps reranking, hurts first stage | **established** (multi-condition retrieval) | Stage-aware decomposition (EMNLP-F 2026) |
| Coverage-aware reranking over generated sub-questions raises coverage | **established** (nugget/report RAG) | LANCER, GeoRAG |
| Near-miss (plausible-but-unhelpful) negatives help reasoning retrievers | **established (synthetic)** | ReasonIR, RTriever-Synth |
| Synthetic negatives can hurt via shortcuts | **established** | CausalNeg |
| Conversation-history negatives help conversational DR | **established** (topical CIR) | HAConvDR |
| **Whether errors of strong systems on reasoning-oriented temporal and conversational retrieval are dominated by same-need near-misses (vs. topical errors or sibling confusion)** | **open** | our BM25 diagnostics suggest yes (§6 of the task analysis); untested for strong systems |
| **Whether typing near-misses by the *violated constraint* and conditioning the scorer on an *explicit, deployable constraint state* beats untyped near-miss training** | **open** | no study found |
| **Whether a single constraint-conditioned reranker transfers across constraint types (temporal ↔ conversational) and to unseen domains** | **open** | no study found; RETECO is the first benchmark pairing both |
| **How much of RECOR's gains depend on privileged, gold-derived reasoning, and how much a deployable predictor recovers** | **open** | the field is used in RECOR, but never isolated |

---

## 4. Implications for the research direction

1. Do **not** claim routing, view gating, generic coverage selection, generic hard negatives or trained conversational rewriting. Use them as baselines.
2. The open space is **constraint-typed near-miss discrimination with an explicit, deployable constraint state, evaluated uniformly across temporal and conversational constraints**, together with a **diagnostic decomposition** of where reasoning-oriented retrieval fails (pool recall vs near-miss vs sibling).
3. Given *Don't Overthink* and *Compute Allocation*, the method should live mainly in a **fine-tuned efficient reranker**, with LLMs used offline (state construction) or as optional baselines.
4. Given the knowledge-leakage and unfamiliar-query results and the **new-source hidden test**, every LLM-expansion gain must be accompanied by leave-domain-out and familiarity-stratified analyses.
