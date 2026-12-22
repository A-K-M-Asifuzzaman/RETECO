# Phase 2C protocol (draft for review): Sub-track 2c, full conversational RAG

Status: **draft, not started.** Phase 2C begins only after the Phase 2B results have been reviewed. The generator slot (`G*`) is filled by the Phase 2B selection.

**22 Dec 2026:** amended and made executable by [EXECUTION_PLAN.md](EXECUTION_PLAN.md), which takes precedence where the two differ:
- B-filt is dropped, because the stored runs keep no fused scores.
- Evidence is keyed by `domain/turn_id`.
- ORACLE comes from the Phase 2B outputs, with a judge-drift check.
- CL is checked against the gold passages.
- Generator and judge revisions are pinned.
- The pilot runs on fold 0 with stop gates.

## 1. Pipeline

```
conversation (official history + current question)
  -> frozen Track 2a System E: Phase 1A first stage (BM25 + history, dense) fused by RRF (k = 60)
     with the fine-tuned bge-reranker-base
  -> ranking of depth 100            (official 2c run file; nDCG@10 is computed on it)
  -> top 5 passages, in rank order   (the official evidence boundary)
  -> G*: the selected 2b generator and prompt
  -> answer (provisional JSONL, as in 2b)
```

- **Retrieval stays frozen.** The configuration, the checkpoint (SHA-256 `95945928…141c`) and RRF k = 60 are unchanged.
- **No new dev look for retrieval.** The 2c ranking is the 2a System E ranking, so the 2c dev retrieval score equals the Phase 1D measurement (0.5514). Reporting it is not a new inspection of dev.

## 2. Development data without leakage

- **The final 2a checkpoint was trained on all of train**, so its train rankings are in-sample and optimistic.
- **2C development therefore uses the Phase 1C out-of-fold System E rankings:** `results/phase1c/runs/rerank+fs/track2_recor/<domain>/run_2a_rerank_fs_oof_train.trec`.
  - They cover all 2,113 train turns.
  - Each fold was reranked by a model trained on the other folds.
- **Caveat:** an out-of-fold reranker trained on 4/5 of train is slightly weaker than the final one. This is reported.
- **Splits:**
  - fold 0 (design): prompt development for the retrieved-evidence setting;
  - folds 1–4: all comparisons;
  - dev: closed until a single frozen evaluation is approved.

## 3. Conditions on folds 1–4

| Id | Evidence | Generator | Purpose |
|---|---|---|---|
| A | E ranking | none | retrieval only: nDCG@10, Recall@5, MRR (already measured in Phase 1C) |
| B | E top-5 | G* (P1, as selected in 2b) | the 2c system as built from 2b |
| B-abst | E top-5 | G* with an abstention clause (P2) | calibrated abstention: say what is missing rather than guess |
| ORACLE | gold passages | G* | the 2b setting on the same turns: upper bound for the propagation analysis |
| CLOSED | none | G* | parametric-knowledge baseline: how much is answered, or invented, without evidence |
| B-filt (conditional) | E top-5, minus passages below a fused-score threshold set on folds | G* | runs only if B's error analysis shows that irrelevant top-5 passages lower faithfulness |

- **P2 wording** is fixed on fold 0 before folds 1–4 are generated.
- **The threshold for B-filt** is fit by cross-validation within folds 1–4. It is never tuned on dev.

## 4. Measures (retrieval and generation reported separately, never combined)

**Retrieval**
- Official nDCG@10 (domain macro).
- Diagnostics: Recall@5 (gold passages in the evidence boundary), MRR, and per-domain and per-turn-depth values.

**Generation**
- Proxy judges J1 and J2 on the five dimensions, as in 2b.
- Faithfulness is judged against the system's own top-5 passages, following the official wording "supported by supplied or retrieved passages".
- Correctness and completeness use the reference answer.
- NLI support against the top-5. Lexical diagnostics.

**Abstention**
- Abstention rate, detected by a fixed phrase list fixed on fold 0 and validated by inspection.
- Its appropriateness: the abstention rate when the top-5 contains no gold passage, against when it contains at least one.

## 5. Error propagation analysis (folds 1–4)

- **Strata of turns** by how much gold evidence the top-5 holds: none (Recall@5 = 0), partial, or all.
- **For each stratum, B against ORACLE** on each judge dimension and on NLI support. This shows how much generation quality is lost because of retrieval, and where.
- **Irrelevant passages:** generation quality against the number of non-gold passages in the top-5, holding gold count fixed.
- **Conversation resolution:** turn-depth groups T1–T5+. Also turns where a standalone rewrite of the question differs from the original, if the REWRITE method was informative in 2b.
- **Domain variation:** per-domain values for A, B and ORACLE.
- **Hallucination:** the share of unsupported sentences (NLI) in B, in B-abst and in CLOSED. Stratified by Recall@5 = 0, it shows whether the model fills retrieval gaps with invented content.
- **Faithful abstention:** whether B-abst lowers hallucination in the Recall@5 = 0 stratum without lowering completeness where gold is present.

## 6. Decision rules

- **B-abst replaces B** only if all three hold:
  - the J1 macro is not significantly worse (Holm-corrected p ≥ 0.05 for a decrease);
  - J2 agrees in direction;
  - unsupported-sentence rate in the Recall@5 = 0 stratum falls significantly (p < 0.05).
- **B-filt replaces the current system** only if both hold:
  - J1 faithfulness improves significantly with no significant drop in J1 completeness;
  - J2 agrees in direction.
- **Statistics:** paired clustered bootstrap by conversation, stratified by domain, 10,000 resamples. Holm correction within the family of registered comparisons.

## 7. Single frozen dev evaluation (requires approval)

- After 2C is frozen, one dev run generates 2b and 2c answers for all 858 dev turns.
- The 2c retrieval part is the existing Phase 1D System E dev run, so no retrieval is re-run.
- Generation is scored with the same proxy judges and metrics, and labelled proxy.
- No change is made after the dev result.

## 8. Test-time procedure (January evaluation window)

1. Run System E on the test conversations with the frozen checkpoint (2a and 2c ranking).
2. Generate 2b answers from the organizer-supplied gold passages, and 2c answers from E's top 5.
3. Convert to the organizer schema once it is published. Validate with any official checker, then submit.

## 9. Compute estimate (Kaggle T4×2)

- **Generation:** about 1,669 turns × 4 conditions at about 2.2 s per turn for a 9B model, about 4 h. CLOSED is cheaper.
- **Metrics:** about 1.5 h.
- **Judging:** depends on the Phase 2B judge throughput, which is logged in the design-set judging session.
- The full plan is re-costed before launch.
