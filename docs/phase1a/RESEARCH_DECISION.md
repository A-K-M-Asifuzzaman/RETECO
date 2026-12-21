# Research decision at the Phase 1A gate

All diagnostics below use the train split. Sources are in `results/phase1a/`: `bottleneck_*.json`, `headroom/` and `cmp_train/`.

## What limits nDCG@10

| Candidate limitation | Measurement | Verdict |
|---|---|---|
| A. Candidate recall | With perfect reranking of the top 100, nDCG@10 would reach 0.69 on 1a, 0.77 on 1b and 0.92 on 2a. Missing candidates therefore cost 0.31, 0.23 and 0.08. | Large for Track 1, small for Track 2 |
| B. Semantic retrieval quality | Dense retrieval more than doubles BM25 on Track 1 (dev 0.11 to 0.27). On Track 2 it trails BM25 in BRIGHT-derived domains by up to 0.20. | Largest gain so far; domain-dependent on Track 2 |
| C. Temporal constraints | Removing every explicit-year violation with perfect knowledge gains no more than removing random documents of the same rank (1a excess −0.0007 [−0.0019, +0.0005]). As a label-free filter it loses 0.014. Guidance anchors and the retrieval plan add nothing. Queries with explicit dates are harder (0.19 against 0.25 nDCG@10), but not because of year clashes. | Not the limitation, as far as explicit dates can show |
| D. Conversation context | History is the dominant signal (BM25 0.18 to 0.44). Follow-ups whose gold was already relevant earlier score 0.59, against 0.24 for follow-ups whose gold is all new. | Real; the open problem is new evidence in follow-ups |
| E. Ranking of hard negatives | The gap between perfect and actual ordering of the same top 100 is 0.44 on 1a, 0.49 on 1b and 0.43 on 2a. A zero-shot cross-encoder makes it worse. | Largest remaining gap |

**Answer: F, a combination.** Ranking inside the candidate pool (E) is the largest gap on every track, recall (A) adds a second large gap on Track 1, and representation quality (B) varies by domain on Track 2. Temporal constraint violations (C), as far as explicit years can measure them, explain almost nothing.

## What happens to TRACE

TRACE claims that training a reranker on near-miss negatives *typed by the constraint they violate* beats ordinary hard negatives.

- **Gate DG-1 is withdrawn.** It passed because more than half of the false positives sit close to gold passages. A dense retriever returns close passages by design, so that rate does not show headroom. Once removal is compared with random removal at the same ranks, the value specific to each type is small:

  | Type | Value beyond rank (nDCG@10) |
  |---|---|
  | Near-miss | 0.013 to 0.019 |
  | Context (Track 2) | 0.025 |
  | Sibling requirement | 0.004 to 0.010 |
  | Temporal | 0 |

  Even these are upper bounds, reached only by removing every such document with perfect knowledge.
- **The temporal half of TRACE is falsified as a lever.** Temporal negatives should be dropped.
- **The Track 2 half is not falsified, but its ceiling is low.** Showing such a small effect needs all five folds. The planned two-fold pilot gives intervals 0.011 to 0.031 wide either side of the estimate, so it cannot detect its own 0.01 threshold.
- **Every gain so far comes from standard components:** a dense retriever, rank fusion and an off-the-shelf reranker. None of it supports a novel claim. A finding that could support one is a controlled training result in which type matters with rank held fixed. That is Phase 1B.

## Things this gate does not settle

- Whether a *trained* reranker closes the ranking gap. Only a zero-shot model has been tried, and it truncates long Track 2 histories at 512 tokens.
- Implicit temporal constraints, such as "after the hard fork" with no year. The regex extractor cannot see them.
- How Track 2 test topic IDs are kept distinct across domains, and whether test turns include `conversation_history`. Both are still unanswered by the organizers.

## Decision

Keep the engineering baseline (`P1A-T1A/T1B-FINAL`, and BM25 with history for 2a until something beats it on train). Move to the single experiment in `PHASE1B_RECOMMENDATION.md`. Do not scale TRACE or start temporal work before that result is in.
