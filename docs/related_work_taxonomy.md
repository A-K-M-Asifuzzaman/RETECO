# Related-Work Taxonomy

The organizing axis is **where the "reasoning" lives in the pipeline** (following the stage view of Wei et al.'s 2026 RIR survey), crossed with **which constraint type the relevance depends on**. Only verified works are named (see `docs/verified_bibliography.md`). ★ marks the closest works to the proposed TRACE.

```
Reasoning-oriented retrieval
├── 0. Benchmarks
│   ├── Reasoning-intensive (single-turn): BRIGHT, RAR-b, BRIGHT-Pro★, MM-BRIGHT
│   ├── Temporal: NTCIR-style temporal IR (not verified, not cited), TimeQA, SituatedQA, TempLAMA, TempReason,
│   │             ComplexTempQA, TempRAGEval (MRAG), TimelyQABench, **TEMPO**★
│   └── Conversational: CAsT 2019, QReCC, TopiOCQA, TREC iKAT 2023, MTRAG, CORAL, **RECOR**★
│
├── 1. Query side (reasoning before retrieval)
│   ├── Expansion / hypothetical docs: HyDE, Query2doc, LLM-QE (Jagerman), CSQE, GRF, Step-Back, Least-to-Most
│   │   └── cautions: knowledge leakage (HyDE), unfamiliar/ambiguous-query failure
│   ├── Learned query reasoning: TongSearch-QR (RL), Rewrite-Retrieve-Read
│   ├── Decomposition: Self-Ask, IRCoT, stage-aware decomposition★, PruneRAG, query-decomposition RAG
│   ├── Conversational rewriting: CANARD, T5-CQR (Vakulenko; Lin), LLM4CS, ConvGQR, RetPO, ConvSearch-R1
│   └── Temporal query understanding: HeidelTime, SUTime, TempEval-3 (extraction); Kanhabua & Nørvåg, Metzler et al.
│
├── 2. Representation side (reasoning inside the retriever)
│   ├── Sparse / lexical: BM25, SPLADE, SPLADE++ (distillation + hard negatives)
│   ├── Dense bi-encoders: DPR, ANCE, Contriever, E5, E5-Mistral, BGE / C-Pack, BGE-M3, GritLM, NV-Embed,
│   │                      Qwen3-Embedding, Instructor, Promptriever★ (instruction-conditioned)
│   ├── Late interaction: ColBERT, ColBERTv2, SmallReason-ColBERT
│   ├── Reasoning retrievers: ReasonIR★, RaDeR, DIVER★, ReasonEmbed, CRE-T1, RTriever★
│   ├── Temporal retrievers: TempRetriever, TSM, TMRL, TPOUR★, TEMPS★, BiTimeBERT, time masking
│   └── Conversational DR: ConvDR, CQE, COTED, HAConvDR★, ChatRetriever, QRACDR, ConvMix, CONVERSER, ZeCo, InstructoR
│
├── 3. Ranking side (reasoning after retrieval)
│   ├── Cross-encoders: monoBERT, monoT5, RankT5, LCE (Gao et al.), "Squeezing water" tricks
│   ├── LLM rerankers: RankGPT, RankVicuna, RankZephyr, FIRST, PRP (pairwise), Setwise, fine-grained labels
│   ├── Reasoning rerankers: Rank1, Rank-R1, Rank-K, ReasonRank, JudgeRank, LimRank, DeAR, reranker-guided search
│   │   └── counter-evidence: Don't "Overthink" Passage Reranking★
│   ├── Answerability / distractor-aware: CLEAR★ (conversational)
│   └── Set / coverage: MMR, IA-Select, xQuAD, PM2, α-nDCG, DPP, submodular (Lin & Bilmes; Nemhauser),
│                       SetRank, Set-Encoder, LANCER★, GeoRAG
│
├── 4. Control side (how much reasoning, when)
│   ├── Adaptive retrieval / RAG: FLARE, Self-RAG, Adaptive-RAG, SKR, SeaKR, DRAGIN, CRAG, MBA-RAG, "When not to trust LMs"
│   ├── Adaptive reranking: GAR (+ RIR reproduction), AcuRank
│   ├── QPP / confidence: Clarity, NQC, weakly-supervised neural QPP, QPP for neural IR, conversational QPP,
│   │                     QPP limitations for selective processing, Magnitude Mirage★
│   ├── Routing / cascades / early exit: FrugalGPT, RouteLLM, cascade ranking (Wang et al. 2011), early-exit BERT
│   ├── Difficulty-gated view fusion on TEMPO: Holdcroft et al.★
│   └── Compute allocation / cost: Compute Allocation for RIR★, "Are LLM-based retrievers worth their cost?"★
│
├── 5. Training signal
│   ├── Negatives: RocketQA, STAR/ADORE, TAS-B, Margin-MSE, NV-Retriever (positive-aware),
│   │              false negatives (Cai et al.; Hard Lessons; CCR), synthetic (SyNeg, CausalNeg★, ReasonIR★, RTriever★)
│   ├── Objectives: InfoNCE (CPC), RankNet→LambdaMART, ListNet, knowledge distillation, curriculum learning, LoRA
│   └── Privileged information: LUPI (Vapnik & Vashist), generalized distillation (Lopez-Paz et al.)
│
└── 6. Agentic / iterative search
    └── ReAct, DSP, Baleen, MDR, IRCoT, Search-R1, Search-o1, ChatR1
```

## Where TRACE sits

- **Stage:** ranking side (3), with a query-side *constraint state* (1) that is *not* used to rewrite the first-stage query. This follows the stage-aware decomposition finding.
- **Training signal (5):** real, constraint-typed near-miss negatives with a positive-aware false-negative guard. This differs from synthetic (ReasonIR, RTriever, CausalNeg) and untyped (RocketQA, NV-Retriever) negatives.
- **Constraint coverage:** temporal *and* conversational constraints in one scorer. No verified prior method is evaluated on both.
- **Control (4):** not claimed. Difficulty-gated fusion and QPP are reused as baselines and for the cost–quality frontier.
