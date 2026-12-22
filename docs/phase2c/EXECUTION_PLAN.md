# Phase 2C execution plan: Sub-track 2c, full conversational RAG

**Status (22 Dec 2026):** prepared for review. Nothing in this plan has been run, and no GPU job is launched until (1) the collaborator confirms the setup and (2) the research lead approves this plan. All numbers marked *estimate* are projections from measured Phase 2B runs, not results.

**Scope:** train data only.
- The pilot uses fold 0.
- All comparisons use folds 1–4.
- Dev and test are untouched.
- This plan does not change any Phase 1 or Phase 2B registration, run or result.

**Base document:** [PROTOCOL_DRAFT.md](PROTOCOL_DRAFT.md). Section 2 below lists every change to it and the evidence for each.

## 1. Pipeline

```
conversation (official history + current question)
  -> frozen Track 2a System E (first stage fused by RRF k=60 with the fine-tuned bge-reranker-base;
     checkpoint SHA-256 95945928…141c, unchanged)
  -> depth-100 ranking         (the official 2c run file; nDCG@10 is computed on it)
  -> top 5 passages, in rank order       results/phase2c/evidence/<name>_top5.json
  -> G*: the Phase 2B winning generator at the revision recorded in Phase 2B
  -> answer                    (provisional JSONL: turn_id, domain, answer)
```

**Generator.** The generator is a parameter (`--generator`). It can only be one of the three Phase 2B finalists, at the exact weights Phase 2B used:

| Key | Model | Revision |
|---|---|---|
| `qwen35_9b` | `Qwen/Qwen3.5-9B` | `c2022362…` |
| `granite42_8b` | `ibm-granite/granite-4.2-8b` | `a7042144…` |
| `qwen35_4b` | `Qwen/Qwen3.5-4B` | `851bf6e8…` |

No winner is declared here. G* is whichever model the pre-registered Phase 2B selection rule picks.

**Development rankings.** These are the Phase 1C out-of-fold System E rankings:
- each train fold was reranked by a model trained on the other four folds;
- they cover all 2,113 train turns;
- the folds are the same `configs/folds_train_v1.json` that Phase 2B uses.

The final checkpoint saw all of train, so its train rankings would be optimistic and are not used.

**Code.**
- [scripts/p2c_evidence.py](../../scripts/p2c_evidence.py) builds the top-5 evidence files on CPU.
- [scripts/p2b_generate.py](../../scripts/p2b_generate.py) takes an `evidence` key per job.
- [scripts/p2b_judge.py](../../scripts/p2b_judge.py) and [scripts/p2b_metrics.py](../../scripts/p2b_metrics.py) take `--evidence`.
- [scripts/p2c_build.py](../../scripts/p2c_build.py) writes the Kaggle notebooks.
- [tests/test_p2c.py](../../tests/test_p2c.py) checks all of the above.

## 2. What the inspection found, and the changes to the draft protocol

| Finding (inspected 22 Dec) | Consequence |
|---|---|
| The out-of-fold `.trec` runs are git-ignored and exist only on the research lead's disk. | The top-5 ids per train turn are committed as `results/phase2c/evidence/train_oof_top5.json` (650 KB together with the strata file). The collaborator gets them with the code. |
| The run files' score column is `1001 - rank` on every line, so the fused scores were not stored. | **B-filt (a fused-score threshold) is dropped.** It cannot be built from the stored runs. Regenerating the scores would mean re-running Phase 1C. A rank-cutoff variant would be a new registration and is not proposed. |
| Turn ids repeat across domains: 1,287 distinct ids cover 2,113 train turns. The draft `--evidence` hook was keyed by turn id alone. | Evidence is keyed `domain/turn_id`, and a missing key is an error. The hook had never run, so no Phase 2B result is affected. |
| Top-5 evidence averages 1,638 words per turn, against 845 for the gold passages (folds 1–4). | All cost estimates scale prompt-bound work by 1.2–1.9×. |
| Top-5 gold coverage on folds 1–4: no gold in 413 turns (24.7%), some in 441 (26.4%), all in 815 (48.8%). These span 226, 201 and 310 of the 393 conversations. | The error-propagation strata are large enough for conversation-clustered intervals. |
| Phase 2B read each generator's revision from the hub at run time. | 2C pins each generator to the revision recorded in Phase 2B, and pins both judges (J1 `3af5ca29…`, J2 `fb3313d2…`). |
| Phase 2B notebooks download all of `track2_recor/`, dev labels included, though no step reads them. | The collaborator's notebooks download train files and the corpus only. A notebook stops if any dev file appears. |
| Phase 2B already judged G*'s gold-evidence answers on folds 1–4 (J1 and J2, session `reteco-p2b-judge-s`). | ORACLE is **not regenerated**. A 100-turn re-judge in each 2C judge session measures judge drift (section 5). |
| The closed-book baseline has no passages to check against. | CL is judged and NLI-checked against the gold passages. B and BA also get an NLI check against gold, so hallucination is compared on one common yardstick. Faithfulness to the system's own top 5, as the official wording asks, stays the primary faithfulness measure for B and BA. |

## 3. Conditions (folds 1–4, 1,669 turns, G* only)

| Id | Evidence | Prompt | Role | New GPU work |
|---|---|---|---|---|
| A | System E ranking | none | Retrieval: nDCG@10, Recall@5, MRR | none (Phase 1C out-of-fold runs; computed locally on CPU) |
| B | E top-5 | P1 (frozen in 2B) | The 2c system: 2a retriever + 2b generator | generate, metrics, J1, J2 |
| BA = C1 | E top-5 | P2 = P1 + calibrated abstention | Controlled improvement: say what is missing instead of guessing | generate, metrics, J1, J2 |
| CL | none | PC = P1 without passages | Closed-book reference: what the generator answers, or invents, without evidence | generate, metrics, J1 |
| ORACLE | gold passages | P1 | Upper bound for error propagation | none (Phase 2B outputs), plus the 100-turn drift re-judge |
| C2 (conditional) | E top-5 | P1 + the method Phase 2B adopts, if any | Carries a 2B finding into 2c | only if Phase 2B adopts a method, and only within budget (section 6) |

Retrieval and generation are always reported separately. No combined metric is formed.

## 4. Stages, gates and stopping conditions

Every stage is one Kaggle notebook built by `p2c_build.py`. It is pinned to one Git commit and verifies three things before any model loads:
- the commit hash;
- the dataset files against `configs/manifest_v1.1.sha256`;
- that no dev file is present.

Every notebook writes `session_meta.json`: commit, set-up and per-step return codes, `wall_hours`, `estimated_charged_gpu_hours`, `actual_charged_gpu_hours` (null until the account owner reports quota before and after), and peak GPU memory.

### Stage 0: pilot (`reteco-p2c-pilot`, fold 0, 120 turns, the Phase 2B winner G*, B and BA)

Approved on 22 Dec 2026 for the collaborator's account, pilot only, at most 3.5 charged GPU-hours.

**Option A (approved by the research lead, 22 Dec 2026, after the charged-budget correction):** the pilot waits for the Phase 2B winner G* and runs only G* under B and BA. CL is left out: it has no retrieved passages, and judging on gold passages was validated in 2B. The earlier design (all three finalists × B, CL, BA) did not fit 3.5 charged GPU-h (see below). **Its scores never choose the generator.**

- **Sample** (registered before any 2C output: [scripts/p2c_pilot_sample.py](../../scripts/p2c_pilot_sample.py), seed 20271222):
  - **Generation:** 120 fold-0 turns in `results/phase2c/pilot_generate.json`.
    - Every one of the 11 domains, with 11 turns each (10 for drones, the smallest).
    - Within a domain, a round-robin over gold coverage (none/partial/all) × turn depth (T1–T5+).
    - 68 conversations. Depth: T1 33, T2 25, T3 25, T4 18, T5+ 19. Coverage: all 53, partial 22, none 45.
    - The no-gold stratum is deliberately over-represented (37%, against 23% of fold 0), because gate G4 is tested there.
  - **Judges:** a 40-turn subset in `pilot_judge.json`, 3–4 per domain, covering all three coverage strata.
  - **Replaced:** the earlier every-k-th rule. It cut off in domain order, so robotics got 1 turn and sustainable_living none.
- **Generation:** G* × {B, BA} on the 120 turns.
- **Judges:** J1 and J2 on both systems, on the 40 judge turns (400 prompts each). This only shows the judges run on top-5 prompts and measures their throughput.
- **Metrics:** both systems, run last because no gate needs them; refused by the guard if they no longer fit.
- **Charged-GPU budget guard** ([scripts/budget_guard.py](../../scripts/budget_guard.py); corrected 22 Dec after the research lead's review):
  - Kaggle charged about 2 GPU-hours per wall-clock hour of T4 ×2 on the research lead's account. **Measured later the same day:** two read-only quota readings during one running T4 ×2 session (`results/phase2c/quota_log.jsonl`) show about 1.0 charged GPU-hour per wall-clock hour, not 2. The guard keeps the factor 2 and the 80-minute cap as a conservative bound unless the research lead changes them. The notebook cannot see container start-up before its first line or output saving after its last; 10 minutes are allowed for both.
  - Budget 3.5 charged GPU-h, whole session at most 80 minutes. In-notebook ceiling = min(80, 60 × 3.5 / 2) − 10 = **70 minutes** from the notebook's first line; commands are killed 3 minutes before it so `session_meta.json` is written.
  - `estimated_charged_gpu_hours = 2 × (wall_hours + 10/60)`, at most 2.67 at the ceiling. `actual_charged_gpu_hours` = quota used after − before, from the collaborator's quota display.
  - Clone, pip, data download and every step run in their own process group under the same deadline: SIGTERM, then SIGKILL after 30 s. Files already written stay. After a kill, nothing else starts.
  - A step starts only if its minimum time fits (minutes: generate = G*'s 2B load + its B job at 1.2× its 2B per-turn rate, i.e. 20 / 14 / 6 for Qwen3.5-9B / Granite / Qwen3.5-4B; J1 20, J2 8, metrics 10 and 5; lower bounds from 2B logs). Judging writes nothing until its batch ends, so a judge that cannot finish is not started.
  - Tested with simulated steps ([tests/test_budget_guard.py](../../tests/test_budget_guard.py)); a mutation that signals only the step's main process leaves its child and grandchild alive and fails the test.
  - If the guard stops the pilot before all gates are tested, the pilot is reported **incomplete**. The limit is not raised and no gate is declared passed.

**Feasibility under the charged budget (projection from 2B logs, not a result).** Setup 4–5 min; generation of all 9 jobs 65–91 min (loads 21 min, then the 2B per-turn rates × 1.2–1.9 for top-5 prompts, × 0.6–1.0 for CL); J1 on 40 turns × 9 systems 32–52 min; J2 on 40 × 6 systems 12–25 min. Through J2 that is 114–173 wall minutes, about 4.1–6.1 charged GPU-h. The earlier "2.5–3.1 GPU-h" was wall-clock hours, so the approved pilot never fitted 3.5 charged hours. Within the 70-minute ceiling the pilot as built generates for Granite and Qwen3.5-4B, probably not all of Qwen3.5-9B, and starts no judge: G1 and G3 cannot pass. That design was not launched. **Option A projection** (same scaling; setup, load, B and BA, J1 and J2 on 400 prompts each): through J2 55–70 wall minutes for Qwen3.5-9B, 53–73 for Granite, 40–54 for Qwen3.5-4B, against 67 usable minutes. The slow end for Granite or Qwen3.5-9B can still be cut off; the guard then reports the pilot incomplete.

Gates, all required before Stage 1:

| Gate | Pass condition | If it fails |
|---|---|---|
| G1 setup | Commit and manifest verified; no dev file downloaded; no step killed by the cap before J2 finishes. `failed_models.json` is empty. 120 answers for each of the 2 jobs. | Diagnose from the log. At most one rerun. A second failure stops 2C until the pipeline is fixed locally. |
| G2 context | No out-of-memory error. Turns refit to the context window ≤ 1% per job (reported either way). | Lower `passage_tokens` for 2C as an amendment, rerun the pilot once. |
| G3 judge validity | Invalid judge outputs ≤ 1% per system for J1 and J2 on top-5 prompts. | Stop 2C judging. The judges were validated on gold-evidence prompts only. |
| G4 abstention behaviour | The research lead reads the fold-0 BA answers and fixes the abstention phrase list before looking at any folds 1–4 output. Then: the abstention rate in the *all-gold* stratum ≤ 15%, and the rate in the *no-gold* stratum is higher than in the all-gold stratum. | One revision of the P2 wording, re-piloted on BA only (about 0.5 GPU-h). If it fails again, BA is dropped from Stage 1 and reported as a negative feasibility result. |
| G5 session length | Measured pilot throughput projects each Stage 1 session at ≤ 9 h (Kaggle stops sessions at 12 h). | Split the session further before launch. |

### Stage 1: controlled evaluation (folds 1–4, G* only)

Starts only after the Phase 2B selection is reported and accepted, and after Stage 0 passes.

| Session | Steps | Reads |
|---|---|---|
| `reteco-p2c-gen` | generate B, CL, BA (in that order) | — |
| `reteco-p2c-eval` | metrics (B/BA vs own top-5 incl. BERTScore; CL vs gold; B/BA NLI vs gold); J2 on B, BA; J2 drift re-judge (100 turns) | gen output |
| `reteco-p2c-j1` | J1 on B, BA, CL; J1 drift re-judge (100 turns) | gen output |

Stopping conditions in Stage 1:
- **Failed step:** a failed step is not rerun blindly. The log is read first, and each session is rerun at most once.
- **Judge drift:**
  - **Threshold:** drift is too large if the mean |Δ| over the 100 drift turns is above 0.02 on the normalized macro, or above 0.05 on any single dimension, against the Phase 2B scores for the same answers.
  - **If it is too large:** ORACLE must be re-judged by both judges in the same session conditions (about 2.2 GPU-h) before any B-vs-ORACLE comparison is reported. This is a required step, not an option. Its cost is held back from the budget before BA is launched, and no error-propagation result is claimed without it.
- **Budget ceiling:** 27 of the collaborator's ~30 GPU-h. A session whose upper estimate would cross it is not launched, and the remaining work is reported as pending.
- **Nothing beyond this plan:** no dev or test access, and no condition outside this plan, without a written amendment.

## 5. Analyses and decision rules (registered now, before any 2C output exists)

All analyses run locally on CPU after the outputs return.

**Statistics**
- Paired bootstrap clustered by conversation, stratified by domain, domain-macro statistic, 10,000 resamples (`reteco.stats.paired_test`).
- Holm correction within the family of comparisons below.
- Answer length is reported with every comparison.

**Retrieval (A)**
- nDCG@10, Recall@5 and MRR, domain-macro, from the out-of-fold runs.
- Per domain and per turn depth.

**Error propagation (B vs ORACLE)**
- Every judge dimension and NLI support, stratified by gold coverage in the top 5 (none / partial / all).
- By number of non-gold passages in the top 5, holding the gold count fixed.
- By turn depth (T1–T5+) and by domain.

**Hallucination**
- Share of sentences not supported against the gold passages (NLI) in B, BA and CL.
- In the no-gold stratum this measures whether the generator fills retrieval gaps with invented content.

**Abstention**
- Rate per stratum, using the phrase list fixed at G4.

**Decision rules**

BA against B is a **non-inferiority** test. A non-significant decrease is not evidence that BA is as good as B. This replaces the earlier "not significantly worse" wording.

- **Margin:** δ = 0.02 on the normalized J1 macro (0–1 scale; 0.08 Likert points averaged over the five dimensions).
  - Fixed now, before any 2C output, from Phase 2B fold-0 screening (train design data, already observed).
  - On that data the shortlisted generators differed by 0.024 (Granite 0.915 against Qwen3.5-9B 0.891) and 0.036 (against Qwen3.5-4B 0.879).
  - So δ is below the smallest quality gap that separated candidate models.
- **The bound:** the one-sided 95% lower bound (5th percentile) of the paired bootstrap of BA − B.
  - Clustered by conversation, stratified by domain, domain-macro statistic, 10,000 resamples, seed 0.
  - It is `lower95_one_sided` in `reteco.stats.paired_test`.
- **BA replaces B** only if all of the following hold:
  1. J1 macro: lower bound > −0.02;
  2. J2 macro, the independent judge: lower bound > −0.02;
  3. J1 completeness and J1 correctness, each: lower bound > −0.05. The macro averages five dimensions and would dilute a loss concentrated in the two that abstention can hurt;
  4. superiority on hallucination: the unsupported-sentence rate against gold passages, in the no-gold stratum, is lower for BA, with one-sided sign-flip p < 0.05.
- **Inconclusive results:** if a bound cannot exclude the margin because the interval is wide, the result is reported as inconclusive and B is kept. Nothing is re-run to narrow it.
- **The family** for Holm correction is the hallucination test (4), plus the C2 comparison if C2 runs. The non-inferiority conditions are joint requirements, so all must hold; they are not separate claims.
- **C2**, if run, replaces the current system only by the same rule Phase 2B used for adopting that method.
- **Otherwise the submitted 2c system is B.**

Known risk: the official GPT-4o judge compares every answer with a reference answer, and every reference answers the question. So abstention may be penalised on correctness and completeness even when it is the honest response. BA is therefore a hypothesis test, not an expected gain.

## 6. Compute budget (collaborator account, Kaggle T4 ×2)

**Measured bases** (Phase 2B, folds 1–4, 1,669 turns, gold evidence):

| Generator | Load | Generation |
|---|---|---|
| Qwen3.5-9B | 846 s | 3,521 s |
| Granite-4.2-8B | 253 s | 6,301 s |
| Qwen3.5-4B | 142 s | 2,419 s |

- **Metrics:** 8,080 s for 5 systems.
- **J1:** 27,390 prompts in 12,811 s (about 7,700 prompts/h), plus about 0.25 h to load.
- **J2:** 11,850 prompts in 3,481 s (about 12,250 prompts/h), plus about 0.1 h to load.
- **Notebook setup:** about 0.1 h.

**Scaling:** prompt-bound work on B and BA is scaled by 1.2–1.9×, and CL by 0.6–1.0×.

| Stage (G* = Qwen3.5-9B / Granite-4.2-8B / Qwen3.5-4B) | Estimate, **wall-clock** h on T4 ×2 (charged ≈ 2×) |
|---|---|
| Stage 0 pilot (option A, G* × B/BA, through J2) | 0.7–1.2 |
| Stage 1 `gen` | 3.3–5.0 / 5.4–8.6 / 2.2–3.4 |
| Stage 1 `eval` (metrics + J2 + drift) | 3.4–4.7 |
| Stage 1 `j1` (J1 + drift) | 4.1–5.9 |
| **Planned total** | **11.5–16.8 / 13.6–20.4 / 10.4–15.2** |
| Charged equivalent of the planned total (≈ 2×) | 21–41, more than the ~30 charged hours available |
| Required if drift exceeds the threshold: ORACLE re-judge by J1 and J2 (held back before BA is launched) | about 2.2 |
| Conditional: C2 | about 4–6 (only if the reserve is unused; otherwise on the research lead's account after the quota reset) |

**Priority order** (set by the research lead on 22 Dec; drop from the bottom if compute runs short):
1. Pilot.
2. B with metrics and J1.
3. Independent J2 validation of B.
4. CL.
5. BA with J1 and J2.
6. C2.

The drift-triggered ORACLE re-judge is not on this list. If the drift check fails, it is required for any error-propagation claim, and its cost is held back before item 5 is launched.

Stage 1 needs separate approval. It is not covered by the pilot approval. **These estimates were written in wall-clock hours;** in charged hours (≈ 2×) the planned total exceeds the collaborator's quota, so Stage 1 must be re-budgeted in charged hours, with a guard per session, before it is proposed. `p2c_build.py` refuses to build Stage 1 notebooks until then.

B alone, measured against the existing ORACLE, already answers the central 2c question: how much generation quality is lost to retrieval, and where.

## 7. Dependencies on Phase 2B

| Dependency | Needed for | State on 22 Dec |
|---|---|---|
| G* from the pre-registered selection rule (J1 macro on folds 1–4, J2 agreement, Holm) | Stage 1 only | Judging running on the research lead's account (`reteco-p2b-judge-s`) |
| Research lead's review of the 2B selection | Stage 1 only | Pending |
| ORACLE scores (G* gold-evidence answers, J1 and J2, folds 1–4) | Analysis and drift check | Same running session |
| P1 frozen; J1/J2 validated with pinned revisions | All stages | Done (design-set judging, committed) |
| 2B method ablations (P0, CITE, REWRITE) | C2 only (conditional) | Not started; may wait for the research lead's weekly quota |

The pilot depends on none of these. It can run as soon as it is approved.

## 8. Data separation

- **Collaborator notebooks** download `benchmark_train.json`, `qrels_train.txt` and `documents.jsonl` only.
- **Use of train labels:**
  - gold ids enter only the strata file and the analysis;
  - every prompt passes the document-id firewall;
  - no prompt contains the current turn's reference answer or `subquestion_reasoning` (checked for all 2,113 turns in `tests/test_p2c.py`).
- **Dev** stays closed. The single frozen dev evaluation (protocol section 7) needs separate approval and runs on the research lead's account. The dev System E runs exist only there.
- **Test** needs the frozen System E checkpoint, which stays on the research lead's account. Test-time 2c runs in the January window, using the same scripts and the official schema once published.
  - Known gap: `load_turns` keeps only turns that have gold ids, which test turns will not have. It needs a one-line change then, when the test format is known.

## 9. Governance

- **The collaborator** runs the notebooks on their own Kaggle account, logged in themselves.
  - Collaborator account: `asifxzaman`, a friend of the research lead, not the research lead's own account (confirmed by the research lead, 22 Dec 2026). The research lead reports the collaborator's consent to contribute GPU time.
  - Still to come from the collaborator in writing, before the pilot: GPU access on their account, sufficient remaining quota, agreement to run the pilot, and agreement to share outputs and logs. Consent to be named in the acknowledgements is asked for separately.
  - A token for this account was pasted into the research lead's conversation. It is not used; the collaborator is asked to revoke it. The research lead's own Kaggle commands run with an empty config directory, so the command-line tool cannot fall back to any other account's key.
  - No password, API token, Kaggle key or Hugging Face token is requested, stored or needed: code, data and models are public.
  - If they use the Kaggle command-line tool, their token stays on their own machine.
- **Results come back by one of two routes:**
  - the collaborator shares the notebooks with the research lead's Kaggle account as viewer;
  - or they download the notebook output and send it.
- **Every returned session** is checked against its `session_meta.json` (commit, return codes, wall and estimated charged hours) before use, together with the collaborator's quota readings from just before and just after the run.
- **GPU-hours** used on the collaborator's account are logged separately in the Phase 2C report.
- **Credit:** the paper's acknowledgements credit the collaborator's compute, with their consent.

## 10. Reproducing a stage

```
# local, CPU only (already done; the outputs are committed)
python scripts/p2c_evidence.py --data data/reteco_v1.1 --split train --name train_oof --out results/phase2c/evidence \
  --runs 'results/phase1c/runs/rerank+fs/track2_recor/{domain}/run_2a_rerank_fs_oof_train.trec'
python tests/test_p2c.py && python tests/test_p2b.py

# notebooks for one Kaggle account at one pushed commit
python scripts/p2c_build.py pilot --owner <kaggle-username> --git <commit>
python scripts/p2c_build.py gen   --owner <kaggle-username> --git <commit> --generator <G*>   # after 2B selection
python scripts/p2c_build.py eval  --owner <kaggle-username> --git <commit> --generator <G*>
python scripts/p2c_build.py j1    --owner <kaggle-username> --git <commit> --generator <G*>
```

How the collaborator runs a notebook is described in [COLLABORATOR_RUNBOOK.md](COLLABORATOR_RUNBOOK.md).
