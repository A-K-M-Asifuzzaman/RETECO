# Focused literature comparison (Phase 1D)

**Purpose:** check, before the paper makes any claim, whether system E's components or its analysis are new.

**Sources:**
- `references/papers.bib` (entries verified in Phase 1A with `scripts/verify_refs.py`);
- two papers added in Phase 1D, now in `instructor_handoff/RETECO/paper/reteco_refs.bib`, each checked by reading the paper's own text (arXiv HTML and CEUR PDF).

## Component by component

| Component of E | Closest prior work | What that work does | New here? |
|---|---|---|---|
| Reciprocal rank fusion, k = 60 | `cormack2009reciprocal`; analysis in `bruch2023an` | RRF over several rankings, k = 60 | No |
| Hybrid BM25 + dense first stage | `lin2021pyserini`; `xiao2024cpack` (BGE models) | standard sparse + dense retrieval and fusion | No |
| Cross-encoder reranking of first-stage candidates | `nogueira2019passage` (monoBERT) | rerank BM25's top-k with a BERT cross-encoder | No |
| Listwise loss over a positive plus retriever-mined hard negatives | `gao2021rethink` (localized contrastive estimation); `pradeep2022squeezing`; hard-negative mining `xiong2020approximate`, `qu2021rocketqa`; noisy negatives `thakur2025hard` | train rerankers with a softmax over one positive and negatives sampled from the deployed retriever's top ranks | No; E's recipe is an instance of it |
| Fusing the reranker's ranking with the first-stage ranking after reranking | `wang2026bioasq` (BioASQ 14b, CLEF 2026) | "the cross-encoder ranking is combined with the original retrieval ranking using a second RRF step", k = 60, weights (0.8, 0.2) | No. Prior use is documented; E uses equal weights. |
| Conversation history in the query | `anantha2021opendomain` (QReCC), `dalton2020cast`, `adlakha2022topiocqa`, `vakulenko2021question`, `lin2021multistage`, `lin2021contextualized`, `krasakis2022zeroshot`, `mo2023convgqr`, `mao2022curriculum`, `mo2024historyaware` | rewriting or history-aware encoding | No. E concatenates the official history verbatim and does no rewriting. |
| Multi-turn retrieval with a fine-tuned reranker (shared task) | `caraman2026semeval` (SemEval-2026 Task 8) | RRF hybrid search, then a BGE-reranker-v2-m3 that replaces the fused ranking. Fine-tuning the reranker on hard negatives gave only a marginal gain (nDCG@5 0.396 → 0.402) and was dropped. | Consistent with RETECO Phase 1B: a fine-tuned reranker alone does not beat a strong first stage. RETECO adds post-rerank fusion, which Caraman et al. do not use. |
| Benchmarks | `ali2026recor` (RECOR), `abdallah2026tempo` (TEMPO), `su2024bright` (BRIGHT) | sources of the RETECO data | not a contribution |

## What may count as a contribution (analysis, not method)

These are candidates only. None is claimed as new without a broader search.

1. **Controlled evidence in a reasoning-heavy multi-turn setting.**
   - A fine-tuned reranker that loses to the first stage on its own (−0.032, folds 1–4) still adds +0.087 nDCG@10 once fused with it (frozen plan, four held-out folds).
   - The papers above report post-rerank fusion as a design choice, not as a controlled contrast against reranker-alone in multi-turn retrieval.
2. **Where the complementarity comes from.**
   - per-turn depth;
   - reused versus new evidence;
   - StackExchange-style versus BRIGHT-derived domains.
3. **Methodological negatives with controls.**
   - The rank-matched negative control showed that near-miss "constraint type" mostly stands in for rank (Phase 1B).
   - Fixing the history truncation in a 512-token cross-encoder.

## Search limits

- **What was searched:** the existing verified bibliography, plus one targeted web search ("fusing cross-encoder reranker with first-stage retriever reciprocal rank fusion conversational search multi-turn complementarity").
- **What was not done:** a systematic review. Before the paper calls any analysis "novel", the January step is a scoped search of SIGIR/ECIR/CIKM 2023–2026 and TREC CAsT/iKAT notebooks for reranker–retriever fusion analyses.
- **Default framing:** a SemEval system-description paper with careful controlled ablations.
