# Phase 2B: model selection on folds 1–4 (23 December 2026)

**Status: awaiting the research lead's review.** All scores are proxy scores from open judge models, never official RETECO scores. Dev and test were not used.

**Result:** Granite-4.2-8B is the *sensitivity-stable* winner: `ibm-granite/granite-4.2-8b`, revision `a7042144125ce5ae64f89610e8289647fc000b9a`, prompt P1. It leads outright on both judges in all 125 completions of three missing J2 values (amendment A5), and no tie-break was used. This is not the same as having every judge score observed.

## Scores (domain macro, 0–1)

| Model | J1, 1,669 turns, all observed | J2, 1,668 observed turns | J2, hypothetical range over completions |
|---|---|---|---|
| Granite-4.2-8B | **0.9054** | **0.8462** | 0.84613–0.84621 |
| Qwen3.5-9B | 0.8706 | 0.8158 | 0.81574–0.81581 |
| Qwen3.5-4B | 0.8665 | 0.8155 | 0.81538–0.81546 |

## Comparisons

Bootstrap by conversation, stratified by domain, 10,000 resamples; Holm over all three pairs. The smallest p-value 10,000 resamples can give is 0.0001 (0.0003 after Holm).

| Pair | J1 difference [95% CI] | Holm p | J2 difference, lowest to highest completion | J2 95% CI, widest over the two extremes |
|---|---|---|---|---|
| Granite − Qwen3.5-9B | +0.0348 [+0.0240, +0.0458] | 0.0003 | +0.03032 to +0.03047 | [+0.0233, +0.0375] |
| Granite − Qwen3.5-4B | +0.0390 [+0.0282, +0.0494] | 0.0003 | +0.03068 to +0.03082 | [+0.0235, +0.0380] |
| Qwen3.5-9B − Qwen3.5-4B | +0.0042 [−0.0055, +0.0133] | 0.399 | +0.00028 to +0.00043 | [−0.0068, +0.0070] |

- **Assignments selecting each model:** Granite 125, Qwen3.5-9B 0, Qwen3.5-4B 0. Correcting for the two leader pairs only gives the same 125/0/0.
- **Missing values:** J2, `earth_science/78_turn_1`, completeness, once per model. One value can change a model's mean by at most (1/5) / (249 turns × 11 domains) = 0.000073, and a pair difference by a total range of 0.000146. The J2 leads are about 200 times that range.
- **Generation time per turn** (not needed): Granite 3.78 s, Qwen3.5-9B 2.11 s, Qwen3.5-4B 1.45 s.

## Descriptive evidence (post hoc, unadjusted, not part of the decision)

| Granite minus | J1 corr. | J1 compl. | J1 relev. | J1 coher. | J1 faith. | J2 corr. | J2 compl. | J2 relev. | J2 coher. | J2 faith. | NLI support |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | +0.016 | +0.081 | +0.084 | +0.026 | **−0.032** | +0.018 | +0.040 | +0.051 | +0.017 | +0.027 | **−0.037** |
| Qwen3.5-4B | +0.031 | +0.058 | +0.054 | +0.030 | +0.022 | +0.031 | +0.035 | +0.035 | +0.022 | +0.030 | +0.015 |

Every interval behind this table excludes zero.

- **Judge agreement:** per-turn Spearman correlation of the two judges' macro scores is 0.56 (Granite), 0.72 (Qwen3.5-9B) and 0.66 (Qwen3.5-4B). Where both judges see a difference between Granite and a rival, they agree on its direction in 82% (Qwen3.5-9B) and 81% (Qwen3.5-4B) of turns.
- **Breakdown:** Granite is ahead at every turn depth on both judges. By domain it is ahead everywhere except medical sciences against Qwen3.5-9B on J1 (−0.014).

## Limitations

1. **Faithfulness against Qwen3.5-9B is disputed.** J1 (−0.032) and the NLI check (−0.037) favour Qwen3.5-9B; J2 (+0.027) favours Granite. Granite wins on completeness and relevance. This matters for 2c, where the passages are imperfect.
2. **Answer length.** Granite's answers average 117 words, against 102 and 93; references average 69. On turns where Granite's answer is not longer, its J1 lead remains (+0.027 over Qwen3.5-9B, 499 turns; +0.044 over Qwen3.5-4B, 328 turns). Its J2 lead falls to +0.013 [0.000, +0.026] over Qwen3.5-9B and +0.026 over Qwen3.5-4B. Length explains part of the J2 lead.
3. **Overlap with the references does not favour Granite.** BERTScore is lower than both rivals' (−0.038, −0.053), and ROUGE-L is level with Qwen3.5-9B and lower than Qwen3.5-4B (−0.010).
4. **The judges have limits.** On the design set both passed all 13 targeted checks (accuracy ≥ 0.75), but detecting a single injected factual error was the weakest: 0.78–0.79 for J1 and 0.77–0.81 for J2. The perturbations were synthetic, on fold 0. J1 gives 61–67% of answers a perfect score, so it separates good answers poorly.
5. **Model families.** J1 is a Qwen model and two finalists are Qwen; J2 is a Mistral model. Granite shares a family with neither judge.
6. **No human review yet,** and the gold passages were given to the models, so nothing here measures 2c.

## Compute and reproducibility

- **Session:** `reteco-p2b-judge-s`, T4 ×2, 6.534 h wall, both steps returned 0. Judge revisions and settings equal the validated design-set run. Peak memory 13.4 GiB per GPU.
- **Quota** (account total, read-only): 31.47 h at 16:33 UTC, 32.11 h at 17:11, 32.92 h at 18:02 on 22 December, of 30 h; refresh 26 December. No reading was taken before the session, so its total charge was not measured.
- **Order of commits:** selector 6488660, 9e1d8ad, 69b8b82 (before the job ended) → raw outputs and the refused selection eefa39c → amendment A5, script and tests aa752cc → result 5c812be. No S mean was computed before aa752cc.
- **Files:** `results/phase2b/judge_s/` (raw, `SHA256SUMS`), `results/phase2b/analysis/select_S_{decision,sensitivity,evidence}.json`. The means were also recomputed without project code and match.
- **Rerun (CPU, about a minute):** `scripts/p2b_select_sensitivity.py` and `scripts/p2b_select_evidence.py`; usage is in each file.
