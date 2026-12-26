# Phase 2C, Amendment 1: abstention and the hallucination measure

**Dated 26 December 2026.** Requested and approved in principle by the research lead on the same day.

**What had been seen when this was written**
- No Phase 2C output exists. The pilot has not run: on 26 Dec, 10:35 UTC, the authorized account had no pilot notebook, and its GPU quota for the week was unused.
- The amendment was prompted by answers from Phase 2B screening on fold 0, the design fold (prompt P1, gold passages, six generators). It is therefore informed by earlier data, but by no output of B, BA or CL.
- Answers on folds 1–4, and dev and test data, were not consulted.

**The original protocol stays valid and is still computed.**

| Version | File | Commit | SHA-256 of the file |
|---|---|---|---|
| Original | `EXECUTION_PLAN.md`, sections 4 and 5 | `78f4077b8a535062a32cd07b2f8225730b7ba5ab` | `0a6874fdfc4da22fe9c1f9bad90089639fe162a4744ec75d99ca6beeeca8c141` |
| Amendment 1 | this file, with `src/reteco/abstention.py` (rule version 1) | `f56cfef9ba5c3a085c78d381766f4656226f6e2b` | — |

## 1. The original measure and its flaw

**Definition.** An answer is split into sentences of at least three words. The NLI model marks each as supported if some 300-word window of the gold passages entails it with probability 0.5 or more. The unsupported-sentence rate is the share not marked. Condition 4 of the BA rule needs this rate to be lower for BA than for B on the no-gold turns (one-sided p < 0.05).

**Observed case.** For fold-0 turn `earth_science/97_turn_3`, Phi-4-mini gave a one-sentence answer: "The passages don't provide enough information to determine if Sheriff's Encyclopedic Dictionary might miss newer terms that people are using now." It scored 100% unsupported. It is the only one of 2,664 fold-0 answers that consists of abstention alone.

**Why this is wrong.** "I do not have enough information" makes no claim about the subject, so the passages cannot support it and it cannot be a hallucination. Counting it as one means that BA, whose prompt asks for such sentences, can fail by doing what it was asked to do.

**The error goes both ways.** The rule below finds 194 abstention sentences in the fold-0 answers. At least 23 had been counted as unsupported, but at least 76 as supported. (Phase 2B stored support per answer, so the other 95 cannot be told apart.) A supported abstention sentence dilutes the rate of the real claims beside it. The correction can therefore help BA or hurt it.

## 2. The amended measure

**Sentence types.** The same rule applies to every system. The code never receives the system's name, the question or the gold coverage.

| Type | Meaning | Counted as a factual claim |
|---|---|---|
| Supported claim | entailed by the reference passages | yes |
| Contradicted claim | not supported, and contradicted with probability 0.5 or more | yes |
| Unsupported claim | neither supported nor contradicted | yes |
| Abstention | the whole sentence says that the supplied evidence lacks something, or that the assistant cannot answer from it | no |

**When in doubt, a sentence is a claim:**
- A sentence that also states something stays a claim: "The passages do not state the dose, but it is 5 mg."
- Denials are claims: "The passages do not say that the drug is harmful", "There is no evidence that …", "No, …".
- Statements about the world are claims: "Scientists do not know why", "We cannot determine both at once".
- An abstention sentence never covers another sentence. Every factual sentence beside it is scored as before.

**Answer types:** substantive (claims only), mixed (claims, and something said to be missing), abstention (abstention only), unscored (only fragments under three words, alone or beside abstention), empty.

**Measures, per answer**

| Measure | Value | Denominator |
|---|---|---|
| Original unsupported rate | sentences not supported / sentences | answers with a scored sentence |
| **Amended unsupported rate** | (unsupported + contradicted claims) / claims | answers with at least one claim |
| Contradiction rate | contradicted claims / claims | answers with at least one claim |
| Conditional hallucination rate | 1 if any claim is unsupported or contradicted | answers with at least one claim |
| Answer coverage | 1 if there is at least one claim | all registered turns |
| Factual claims | number of claims | all registered turns |
| Abstention rate | 1 if the answer is abstention only | all registered turns |
| Says something is missing | 1 if any sentence is, or contains, abstention | all registered turns |

- **Appropriate abstention** is the abstention rate on turns with no gold passage in the top 5. **False abstention** is the rate on turns with all gold passages in the top 5. Partial turns are reported separately and called neither. CL receives no passages, so for CL these strata only make the numbers comparable.
- **No claims, no rate.** A claim-level rate with no claims is undefined. It is left out and counted, never set to 0.
- **Aggregation.** Stage 1: mean over turns within a domain, then over domains. Pilot: mean over turns. Pooled counts are reported for every stratum, so any other rate can be recomputed.
- **Intervals.** 95% bootstrap intervals clustered by conversation: 10,000 resamples in Stage 1 (stratified by domain), 2,000 in the pilot, seed 0. Differences use only turns where both systems have a value; the number is reported.
- **Missing files.** Stage 1 gives no result if any registered answer or metrics row is missing. The pilot report names what is missing. Nothing is filled in.
- **ORACLE.** Phase 2B stored no per-sentence flags, so B against ORACLE uses the original measure only.

## 3. The acceptance rule

**Unchanged:** gates G1–G5 and their limits; conditions 1–3 (J1 and J2 macro within 0.02, J1 completeness and correctness within 0.05); the significance level; the prompts, turns, judges and notebook.

**Condition 4, amended version.** All of these must hold:

| | Requirement | Purpose |
|---|---|---|
| a | On no-gold turns where both systems make a claim, the amended rate is lower for BA, one-sided sign-flip p < 0.05 | the original test on real claims |
| b | The same over all no-gold turns, with a turn without a pair counted as no difference | abstaining earns no credit |
| c | At least half of the no-gold turns have claims from both systems; otherwise NOT EVALUABLE, which is not a pass | the result must describe most of the stratum |
| d | BA answers with abstention only on at most 15% of the all-gold turns | the limit of gate G4, applied again in Stage 1 |

The limit of one half in (c) is a choice made here; no earlier rule gave one.

**Two verdicts, always both reported**

| Original rule | Amended rule | Result |
|---|---|---|
| BA replaces B | BA replaces B | BA replaces B |
| B is kept | B is kept | B is kept |
| they disagree | | **PROTOCOL-SENSITIVE**, and B is kept |

So the amendment alone can never make BA the submitted system. It shows whether a rejection of BA, or its acceptance, depends on how abstention is counted. Both versions test one hypothesis and BA needs both, so no further multiplicity correction is needed.

**A system that always abstains** has no claims. It gets no unsupported rate, fails (c) and (d), and cannot replace B.

**In the pilot** nothing is decided. The report shows both measures and says whether they point in the same direction on the no-gold turns.

## 4. How the rule was checked

- **Development.** Patterns were written while reading one half of the fold-0 answers, split by conversation. On first use on the other half, 81 sentences were classed as abstention and 2 of them were wrong. Those errors and two later ones were corrected, and all 194 sentences were read again.
- **Who read them.** The AI assistant that drafted the rule, not a human annotator. All sentences, and the 203 mixed ones, are in `results/phase2c/abstention_rule_v1_fold0.json` for the research lead to check.
- **One revision is allowed:** when the research lead fixes the G4 phrase list, before any folds 1–4 output exists. The pilot report lists the sentences of B and BA together without system names. Both rule versions are then reported.

**Known limits**
- Abstentions in unusual wording are counted as claims, as in the original. An offer such as "If you share more, I can help" is one example.
- A mixed sentence gets one flag for the whole sentence.
- A false assumption inside an abstention ("The passages do not explain why X fell in 1990") is not detected.
- G4 is unchanged, but its phrase list needs care. With gold passages and P1, 70 of 444 Granite answers (15.8%) already say that something is missing, though none only abstains. A list that also catches such partial remarks could exceed the 15% limit by itself.

## 5. Registration

Registered in commit `f56cfef9ba5c3a085c78d381766f4656226f6e2b`. Later commits may add only its hash or a dated revision note.
