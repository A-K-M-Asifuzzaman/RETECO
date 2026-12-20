# Phase 1A audit report

Audited 20–21 December 2026 on branch `research/reteco-phase1a`.

## Component status

| Component | Status | Evidence |
|---|---|---|
| Dataset v1.1 at the pinned revision | COMPLETE | SHA-256 manifest matches for every file |
| Official evaluator | COMPLETE | Agrees with the organizers' `score_runs.py` on 8 of 8 scores |
| BM25 baseline | COMPLETE | Exact reproduction, see `BASELINE_VERIFICATION.md` |
| BGE-base dense baseline | COMPLETE | Runs recovered; cached embeddings tied to a model snapshot |
| Hybrid first stage | COMPLETE | Weights chosen by grouped cross-validation on train |
| Pretrained reranker (zero-shot) | COMPLETE | Worse than the first stage; see `FIRST_EXPERIMENTS.md` |
| TRACE typed-negative miner and trainer | PARTIAL | Code exists; no trained comparison has ever been run |
| DG-2 pilot (typed against standard negatives) | MISSING | Only a zero-shot run on one fold exists |
| Trained checkpoints | MISSING | None exist anywhere |
| System paper | PARTIAL | Draft with result placeholders |
| Generation sub-tracks 2b and 2c | MISSING | Not started |
| Competition registration | BLOCKED on the team | Form is open; one per team |

## What the audit recovered

Public `main` stopped at the BM25 baseline. A second local checkout held seven later commits that had never been pushed: query variants, BGE baselines, hybrid fusion, gate DG-1, the negative miner and the reranker trainer. They are now on this branch with their original authors, dates and messages. Commit hashes in older registry rows refer to that checkout:

| Old | New | Content |
|---|---|---|
| 191338e | 10f03b1 | BM25 query variants |
| 5288372 | 8df38f8 | Kaggle Stage B kernel |
| 5d66ef5 | b904c7a | Fusion and reranking scripts |
| 2827949 | 8aa6b2e | Stage B v2 |
| b3b2b0d | a1ae4b3 | BGE baselines, hybrid, DG-1 |
| f8b6896 | b7a2aa1 | Temporal extractor, negative mining, trainer |
| e47ca50 | 8781a46 | DG-2 pilot kernel |

`results/negatives/train_v1.jsonl` (25 MB, SHA-256 `186998d5…2540`) is kept out of git and can be rebuilt with `scripts/mine_negatives.py`.

## Organizer changes since September

| Date | Change | Effect here |
|---|---|---|
| 12 Oct | Registration opened | The team must submit the form |
| 17 Oct | Official score is a mean over domains, 1b included | `domain_macro` is the official figure |
| 17 Oct | Document IDs must not be used as a feature | Already enforced by tests |
| 17 Oct | Test queries use documents that are not positive for any train or dev query | Memorising gold documents cannot help |
| 26 Oct | Pyserini ships Track 1 indexes and BM25 baselines | Optional; our BM25 already matches |
| 5 Dec | Track 1 test questions will include query-side guidance | Anchors, temporal signals and the retrieval plan are legal inputs |

Still not announced: the submission platform, submission limits, the exact closing date, how Track 2 topic IDs are kept distinct across domains, and whether Track 2 test turns include `conversation_history`. The evaluation window opens on 10 January 2027 and closes no later than 31 January.

## Dataset integrity

Source: `results/phase1a/data_audit.json` and `gold_twins_train.json`.

| Check | Track 1 | Track 2 |
|---|---|---|
| Queries or conversations in both splits | 0 | 0 |
| Identical query text in both splits | 0 | 0 |
| Cross-validation folds that split a query or conversation | 0 | 0 |
| Dev gold documents that are also train gold | 8 of 1,777 | 1 of 741 |
| Exact duplicate documents within a domain, ignoring whitespace | 8,042 | 63,000 (12.4%) |
| Topics whose qrels differ from `gold_ids` | 0 | 7 (gold document absent from the corpus) |
| Top-10 false positives that are unjudged copies of gold (train) | 1 of 11,063 | 34 of 18,556 |

- **Document IDs leak labels in Track 2.** In five domains, 901 of 904 gold IDs follow a "positive" naming pattern. The organizers have banned this signal. Only `scripts/audit_data.py` looks at ID patterns, and only to count them.
- **Privileged fields.** Every Track 2 turn carries `subquestion_reasoning`, which was written with the gold passages in view. No code here reads it. The Track 1 guidance loader reads only the fields promised at test time and never the plan's `gold_ids`; a test enforces this.

## Bug found and fixed

**Track 2 history contained text the official input leaves out.** For long conversations `conversation_history` shortens older turns to their questions. Our loader rebuilt history from neighbouring turns and restored the full answers. This affected 97 of 1,617 train follow-ups and raised train nDCG@10 by 0.005 for BM25 and 0.003 for BGE. History is now the official field, verbatim.

Earlier BGE history scores, including the registered `T2A-DENSEBGEHIST-001` (0.3872 on dev), were produced with the richer input. The official BM25 baseline was not affected.

## Tests

All repository test files pass, as do the organizers' 21 starter-kit tests. `pytrec_eval==0.5` no longer compiles with the current Xcode linker, so the environment uses `pytrec_eval-terrier==0.5.11`, which the organizers now recommend. Recorded scores are identical under both.
