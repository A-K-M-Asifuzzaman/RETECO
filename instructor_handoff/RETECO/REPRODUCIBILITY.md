# Reproducibility

## Versions

| Item | Pin |
|---|---|
| Data | RETECO v1.1, `DataScience-UIBK/RETECO-SemEval2027` @ `c21e10ba8aa60eaa201f60fc4604364469c5ec17`; every file checked against `configs/manifest_v1.1.sha256` |
| Official scorer | `external/RETECO/starter_kit/score_runs.py` (organizers' starter kit) |
| Folds | `configs/folds_train_v1.json`: grouped by conversation or question group, seed 20270101 |
| Dense retriever | `BAAI/bge-base-en-v1.5` snapshot `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` (`results/phase1a/bge/embedding_provenance.json`) |
| Track 1 reranker | `BAAI/bge-reranker-v2-m3`, zero-shot |
| Track 2a reranker base | `BAAI/bge-reranker-base` @ `2cfc18c9415c912f9d8155881c133215df768a70` |
| Generator | `ibm-granite/granite-4.2-8b` @ `a7042144125ce5ae64f89610e8289647fc000b9a`, prompt P1, greedy, vLLM 0.35.0 |
| Judges | J1 `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` @ `3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b`; J2 `mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d27dd71163eb24636a1845883489b542f2` |
| NLI model | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` @ `b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7` |
| Kaggle software | Python 3.13.16, torch 2.11.0+cu130, transformers 5.17.0, `pytrec_eval-terrier==0.5.11` (`requirements/kaggle_p1b.txt`) |
| Mac CPU software | `.venv`: torch 2.14.0, transformers 5.17.0 |

## Final Track 2a checkpoint

- **Hashes and metadata:** SHA-256 of all files in `docs/phase1d/FROZEN_MODEL.md` and `results/phase1d/checkpoint.json`.
- **Not in git** (556 MB).

| Location | Path |
|---|---|
| Local SSD | `results/phase1d/kaggle_train/p1b/final_A_all/model/` |
| Kaggle | private notebook output `asifzaman2743/reteco-p1d-train` v1, `p1b/final_A_all/model/` (original run; no longer available) |
| `model.safetensors` SHA-256 | `95945928be2db51f145b10e144758a21b893fc23755f05cd2d03b5405343141c` |

Fold models from Phase 1C (folds 1–4) are listed in `results/phase1c/checkpoints.json`.

**To retrain:**

```bash
python scripts/build_arms.py                       # rebuilds arms_2a_all.jsonl; check its SHA-256 against FINAL_PROTOCOL.md
python scripts/make_train_kernel.py configs/phase1d_units.json --slug reteco-p1d-train --max_session_s 3300
kaggle kernels push -p notebooks/kaggle/reteco-p1d-train
```

- The seed is fixed, but GPU nondeterminism means the weights will not be bit-identical.
- The fold models showed that scores stay stable across retraining.

## Reproducing each reported number

| Number | Command | Needs GPU? |
|---|---|---|
| Official BM25 baselines | `scripts/run_views.py --retriever bm25 --official --splits train dev --views --out results/phase1a/bm25_repro`, then the official scorer | no |
| Track 1 dev (0.2937 / 0.3067) | re-score the stored runs `results/phase1a/final/track1_tempo/*/run_1{a,b}_final_dev.trec` with the official scorer (`DEMO_GUIDE.md` §1). Done in Phase 1D: identical (`results/phase1d/track1_repro.json`) | no |
| Phase 1A dev statistics | `scripts/compare_runs.py` → `results/phase1a/cmp_dev/` | no |
| Phase 1C out-of-fold | `scripts/p1c_analyze.py --units results/phase1b/kaggle/probe/p1b results/phase1c/kaggle/p1b` (needs the Kaggle score files) | no |
| Phase 1D dev | `results/phase1d/dev_runs/<A,B,D,E>/` hold the exact scored runs (git-ignored; local SSD). E and D are also in the Kaggle output `reteco-p1d-dev` v1. Re-score any of them with the official scorer. `scripts/p1d_dev_eval.py` itself refuses a second run by design. | no |
| Paper and slide numbers | `python scripts/p1d_numbers.py > instructor_handoff/RETECO/paper/numbers.tex` | no |
| Generator selection (2b) | `python scripts/p2b_select_sensitivity.py`, `python scripts/p2b_select_evidence.py` (usage in each file) | no, the judge outputs are in git |
| Pilot tables (2c) | `python scripts/p2c_pilot_report.py` on `results/phase2c/pilot_run/` | no |
| Gate G4 assessment | `python scripts/p2c_g4.py` | no |
| Cost of imperfect retrieval, coverage of the top 5 | `python scripts/p2c_exploratory.py` | no |
| Generation numbers in the paper | `python scripts/p2_numbers.py > instructor_handoff/RETECO/paper/numbers_gen.tex` | no |
| Track 2a dev scores from the checkpoint | Kaggle `reteco-p1d-dev`: `scripts/make_score_kernel.py <SHA>` | yes (T4, minutes) |

## Kaggle GPU use (all phases)

| Phase | Work | GPU hours |
|---|---|---:|
| 1A | zero-shot reranking, all subtracks | 3.05 |
| 1B | fold-0 probe (5 units) | 0.56 |
| 1C | folds 1–4 training and scoring | 1.20 |
| 1D | full-train run | 0.53 |
| 1D | dev scoring | 0.14 |
| 2B | generator selection and judging | 25.22 (session hours) |
| 2C | pilot | 1.30 |
| September 2026 | full-corpus dense encoding, before Phase 1A | about 25.4 (session hours) |
| **Total** | | **about 57.4** |

- **Phase 1D budget:** 1.5 GPU hours.
- **OpenAI API:** never used; no key is configured.

## Credentials

- **Where they live:** Kaggle credentials stay in the user's local Kaggle configuration. None appear in the repository, the notebooks or the datasets.
- **Hugging Face:** the data is public, so no token is needed.
- **Check:** a secret scan runs before every push.

## Tests

```bash
for t in tests/test_*.py; do .venv/bin/python $t; done   # test_arms.py needs the files that scripts/build_arms.py rebuilds
```

The suite covers evaluation, fusion, statistics, the no-document-ID-leak rule, retrieval, negative-arm validity, input packing, generator selection, the abstention rule and the pilot's gates.
