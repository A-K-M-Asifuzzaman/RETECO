# Phase 1C five-fold results (Track 2a, train, out of fold)

- **Sources:** `results/phase1c/fusion_validation.json` and per-topic scores in `results/phase1c/per_topic.json.gz`.
- **Systems** (defined in `INDEPENDENT_VALIDATION.md`):
  - A: BM25 + history.
  - B: global first stage.
  - C: domain-aware fusion.
  - D: trained bge-reranker-base alone.
  - E: D fused with B by equal-weight RRF.
- **Scoring:** every topic is scored by models and weights that never saw its fold.

## Primary population: folds 1–4 (1,669 topics, 393 conversations)

| System | nDCG@10 | MRR | R@10 | R@100 |
|---|---:|---:|---:|---:|
| A BM25 + history | 0.4602 | 0.4747 | 0.5936 | 0.8357 |
| B Global first stage | 0.4786 | 0.4903 | 0.6367 | 0.9066 |
| C Domain-aware fusion | 0.5109 | 0.5285 | 0.6636 | 0.9035 |
| D Reranker alone | 0.4463 | 0.4561 | 0.6173 | 0.9066 |
| **E Reranker + first stage** | **0.5658** | **0.5823** | **0.7230** | 0.9066 |

## All five folds pooled (descriptive; 2,113 topics, 496 conversations; fold 0 suggested the hypothesis)

| System | nDCG@10 | MRR | R@10 | R@100 |
|---|---:|---:|---:|---:|
| A | 0.4541 | 0.4696 | 0.5909 | 0.8293 |
| B | 0.4809 | 0.4949 | 0.6392 | 0.9050 |
| C | 0.5091 | 0.5261 | 0.6604 | 0.8974 |
| D | 0.4498 | 0.4610 | 0.6200 | 0.9050 |
| **E** | **0.5708** | **0.5891** | **0.7276** | 0.9050 |

## Per fold (descriptive)

| Held-out fold | Topics | A | B | C | D | E | E − C |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (exploratory) | 444 | 0.4315 | 0.4868 | 0.5022 | 0.4597 | 0.5875 | +0.085 |
| 1 | 439 | 0.4637 | 0.5066 | 0.5297 | 0.4865 | 0.6153 | +0.086 |
| 2 | 430 | 0.4737 | 0.4606 | 0.4976 | 0.4149 | 0.5324 | +0.035 |
| 3 | 403 | 0.4315 | 0.4770 | 0.5060 | 0.4150 | 0.5330 | +0.027 |
| 4 | 397 | 0.4713 | 0.4710 | 0.5122 | 0.4665 | 0.5790 | +0.067 |

E beats C in every fold. The reranker alone (D) is below the first stage (B) in every fold.

## Candidate lists

- **D and E** reorder B's candidates, so their R@100 equals B's. The fusion gain is entirely a ranking gain within B's top 100, plus B's tail.
- **C** uses its own fused list, with slightly lower R@100 (0.9035 vs 0.9066 on folds 1–4).
- **Untested:** fusing the reranker with C's list instead of B's. It would be a new configuration, chosen after seeing results.

## Per domain (primary folds 1–4, nDCG@10; exploratory)

| Domain | Topics | A | B | C | D | E | E − C |
|---|---:|---:|---:|---:|---:|---:|---:|
| law | 131 | 0.276 | 0.355 | 0.386 | 0.414 | 0.521 | +0.135 |
| politics | 135 | 0.433 | 0.480 | 0.484 | 0.449 | 0.614 | +0.130 |
| drones | 81 | 0.319 | 0.422 | 0.442 | 0.455 | 0.561 | +0.119 |
| hardware | 104 | 0.289 | 0.346 | 0.314 | 0.275 | 0.425 | +0.111 |
| medicalsciences | 106 | 0.178 | 0.288 | 0.406 | 0.475 | 0.512 | +0.106 |
| biology | 196 | 0.652 | 0.568 | 0.634 | 0.676 | 0.684 | +0.050 |
| economics | 151 | 0.479 | 0.502 | 0.509 | 0.410 | 0.550 | +0.040 |
| earth_science | 249 | 0.645 | 0.557 | 0.645 | 0.486 | 0.641 | −0.005 |
| psychology | 185 | 0.574 | 0.592 | 0.589 | 0.454 | 0.578 | −0.011 |
| sustainable_living | 184 | 0.622 | 0.625 | 0.632 | 0.441 | 0.608 | −0.024 |
| robotics | 147 | 0.596 | 0.532 | 0.578 | 0.373 | 0.530 | −0.048 |

- **Where E gains:** in 7 of 11 domains, by +0.04 to +0.135, most in the StackExchange-style domains.
- **Where E trails C:** in four BRIGHT-derived domains (earth_science, psychology, sustainable_living, robotics). There, BM25 + history is already strong, the reranker alone is weak (0.37–0.49), and domain-aware fusion had already shifted weight toward BM25.

## By turn depth (primary folds 1–4; exploratory 95% intervals, 2,000 resamples)

| Turn | Topics | B | C | D | E | E − C | E − B | D − B |
|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | 393 | 0.335 | 0.357 | 0.337 | 0.450 | +0.093 [+0.067, +0.119] | +0.115 [+0.091, +0.140] | +0.002 [−0.032, +0.038] |
| 2 | 393 | 0.510 | 0.546 | 0.515 | 0.616 | +0.070 [+0.042, +0.097] | +0.106 [+0.080, +0.132] | +0.005 [−0.035, +0.044] |
| 3 | 393 | 0.525 | 0.556 | 0.448 | 0.582 | +0.026 [−0.004, +0.056] | +0.058 [+0.028, +0.087] | −0.076 [−0.120, −0.034] |
| 4 | 227 | 0.535 | 0.565 | 0.465 | 0.584 | +0.019 [−0.019, +0.057] | +0.049 [+0.015, +0.082] | −0.070 [−0.124, −0.016] |
| 5+ | 263 | 0.538 | 0.581 | 0.512 | 0.638 | +0.057 [+0.016, +0.103] | +0.100 [+0.062, +0.146] | −0.025 [−0.102, +0.057] |

## By evidence type (primary folds 1–4; exploratory)

| Gold relative to earlier turns | Topics | B | C | D | E | E − C | D − B |
|---|---:|---:|---:|---:|---:|---|---|
| First turn | 393 | 0.335 | 0.357 | 0.337 | 0.450 | +0.093 [+0.067, +0.119] | +0.002 |
| Gold reused from earlier turns | 1,154 | 0.560 | 0.598 | 0.501 | 0.637 | +0.039 [+0.014, +0.061] | −0.060 [−0.098, −0.023] |
| Only new gold | 122 | 0.222 | 0.233 | 0.310 | 0.328 | +0.095 [+0.052, +0.141] | +0.088 [+0.035, +0.140] |
