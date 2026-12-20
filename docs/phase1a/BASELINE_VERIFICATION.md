# Baseline verification

**Result: all three historical development scores are reproduced exactly from raw data.** Every sub-track, split and domain agrees with the recorded run to five decimals.

| Track | Historical dev nDCG@10 | Reproduced | Difference |
|---|---:|---:|---:|
| 1a | 0.1147 | 0.11469 | 0.00000 |
| 1b | 0.1177 | 0.11769 | 0.00000 |
| 2a, history included | 0.4379 | 0.43787 | 0.00000 |

## How it was checked

1. **Data.** All files match `configs/manifest_v1.1.sha256` (Hugging Face revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`). The organizers' `main` still points at this revision.
2. **Recorded runs, official scorer.** The September run files were scored with the organizers' current `score_runs.py` (starter kit `069fd1b`, 6 December 2026). All eight track and split scores match.
3. **New runs from raw text.** `src/reteco/retrieval/bm25.py` re-indexes all 24 domains and scores the official query strings. `results/phase1a/bm25_repro/` holds the metrics.

The reproduction took 307 s with three workers and at most 1.8 GB per worker. The official script needed 1,583 s and 11.8 GB on the same Mac in September. The new scorer is tested against gensim's implementation in `tests/test_retrieval.py`.

## Full metrics (domain macro)

| Sub-track | Split | nDCG@10 | R@10 | R@100 | MRR | MAP@10 | Topics |
|---|---|---:|---:|---:|---:|---:|---:|
| 1a | dev | 0.1147 | 0.1536 | 0.4043 | 0.1540 | 0.0776 | 519 |
| 1a | train | 0.1075 | 0.1403 | 0.3362 | 0.1475 | 0.0752 | 1211 |
| 1b | dev | 0.1177 | 0.1727 | 0.4425 | 0.1167 | 0.0958 | 1214 |
| 1b | train | 0.1024 | 0.1661 | 0.3919 | 0.0986 | 0.0774 | 2762 |
| 2a, turn only | dev | 0.1827 | 0.2794 | 0.5561 | 0.1854 | 0.1358 | 858 |
| 2a, turn only | train | 0.1837 | 0.2761 | 0.5475 | 0.1899 | 0.1366 | 2113 |
| 2a, history included | dev | 0.4379 | 0.5631 | 0.8217 | 0.4620 | 0.3613 | 858 |
| 2a, history included | train | 0.4539 | 0.5904 | 0.8293 | 0.4693 | 0.3739 | 2113 |

## Development nDCG@10 by domain

| Track 1 domain | 1a | 1b |
|---|---:|---:|
| bitcoin | 0.0370 | 0.0299 |
| cardano | 0.1027 | 0.0627 |
| economics | 0.0467 | 0.0463 |
| genealogy | 0.1949 | 0.2183 |
| history | 0.0873 | 0.1015 |
| hsm | 0.2489 | 0.2140 |
| iota | 0.3309 | 0.4195 |
| law | 0.0574 | 0.0549 |
| monero | 0.0320 | 0.0113 |
| politics | 0.2625 | 0.2371 |
| quant | 0.0237 | 0.0403 |
| travel | 0.0442 | 0.0645 |
| workplace | 0.0230 | 0.0297 |

| Track 2 domain | 2a turn only | 2a with history |
|---|---:|---:|
| biology | 0.2034 | 0.6065 |
| drones | 0.1695 | 0.2954 |
| earth_science | 0.2195 | 0.6264 |
| economics | 0.1629 | 0.4739 |
| hardware | 0.1605 | 0.3378 |
| law | 0.1147 | 0.3437 |
| medicalsciences | 0.1168 | 0.1730 |
| politics | 0.1514 | 0.3219 |
| psychology | 0.2596 | 0.5726 |
| robotics | 0.1574 | 0.5123 |
| sustainable_living | 0.2938 | 0.5531 |

## Official aggregation

The organizers settled this on 17 October 2026. nDCG@10 is averaged over the topics of each domain, then over domains, for 1a, 1b and 2a. For 1b every step counts once; steps are no longer averaged within a query first. Our `domain_macro` figure is the official one. `topic_macro` and `query_macro` are diagnostics only.

Order comes from the score column. Ties are broken by document ID, in descending order.

## Reproduce

```bash
export JAVA_HOME=<jdk 21+>; export JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib   # .so on Linux
python scripts/run_views.py --retriever bm25 --official --splits train dev --views --workers 3 --out results/phase1a/bm25_repro
python scripts/evaluate_runs.py --data data/reteco_v1.1 --runs results/phase1a/bm25_repro --split dev --out results/phase1a/bm25_repro/eval_dev.json
```
