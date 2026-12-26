"""Build the Phase 2C Kaggle notebooks (docs/phase2c/EXECUTION_PLAN.md) for one Kaggle account at one pinned commit.

  pilot  fold 0, the registered stratified sample (results/phase2c/pilot_generate.json, 120 turns; judges on the
         40-turn subset pilot_judge.json), the Phase 2B winner only (--generator), B and BA only (option A, approved
         22 Dec 2026: CL has no retrieved passages, and judging on gold passages was validated in 2B). Feasibility,
         P2 wording, abstention phrase list. Steps in gate order (generate, J1, J2, then metrics) under a charged
         budget of 3.5 GPU-hours, a 100-minute shutdown target and a 105-minute session cap (scripts/budget_guard.py).
  gen    folds 1-4, the Phase 2B winner only (--generator): B, BA (abstention) and CL (closed book), then metrics.
  eval   metrics, J2 on B/BA, and a 100-turn J2 re-judge of the winner's Phase 2B answers (judge drift check).
  j1     J1 on B/BA/CL, and the same 100-turn J1 drift check.
         (eval and j1 both read the gen notebook's output; each fits well inside Kaggle's 12-hour session limit.)
  b-gen, b-judge, cl, ba-gen, ba-judge   Stage 1 as five sessions, one condition each (docs/phase2c/AMENDMENT_2_STAGE1.md);
         the same steps as gen, eval and j1, regrouped. The three combined stages stay locked.
Generators and their pinned revisions come from the Phase 2B selection run (results/phase2b/select/out/gen/*/meta.json),
so 2C uses exactly the 2B weights. No step reads dev or test.
usage: p2c_build.py STAGE --owner KAGGLE_USER --git COMMIT [--generator qwen35_9b|granite42_8b|qwen35_4b]"""
import argparse, glob, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/.."
EV = "{CODE}/results/phase2c/evidence/train_oof_top5.json"
EVJ = "results/phase2c/evidence/train_oof_top5.json"  # generation jobs take paths from the repo root
PJ = "{CODE}/results/phase2c/pilot_judge.json"
# pilot budget (research lead, 23 Dec 2026): 3.5 charged GPU-hours; whole T4 x2 session shut down within 100 minutes,
# 105 as the emergency ceiling; no new work after minute 92 (the schedule stops at 87, counted from the first line)
PILOT_BUDGET_H, PILOT_CAP_MIN, PILOT_TARGET_MIN = 3.5, 105, 100
PILOT_CONDITIONS, PILOT_TURNS, PILOT_JUDGE_PROMPTS = ("B", "BA"), 120, 40 * 2 * 5  # turns x systems x dimensions


def pilot_need_min(load_s: float, s_per_turn: float) -> str:
    """Minimum minutes for each pilot step to finish (lower bounds from Phase 2B sessions on the same machine):
    generate: the winner's 2B load + its B job (120 turns at its 2B per-turn rate x 1.2 for top-5 prompts);
    J1: load with download 926 s + 400 prompts at 7,700/h / 1.2; J2: 296 s + 400 at 12,250/h / 1.2; metrics: 5 (vs gold)
    and 10 (with BERTScore) assumed (no 2B GPU measurement). Judging writes nothing until its batch ends, so a judge that cannot finish is
    not started."""
    m = lambda sec: str(-(-int(sec) // 60))
    return ",".join([m(load_s + PILOT_TURNS * s_per_turn * 1.2), m(926 + PILOT_JUDGE_PROMPTS * 1.2 / 7700 * 3600),
                     m(296 + PILOT_JUDGE_PROMPTS * 1.2 / 12250 * 3600), "5", "10"])
# Stage 1 sessions: (sources, session cap in minutes, minimum minutes per step). The minimums are lower bounds: a step that
# cannot finish is not started, because judging writes nothing until its batch ends.
SESSIONS = {"b-gen": ([], 360, "130,10,15"), "b-judge": (["reteco-p2c-b-gen"], 420, "85,15,45,6"), "cl": ([], 480, "80,15,85,15"),
            "ba-gen": ([], 360, "130,10,15"), "ba-judge": (["reteco-p2c-ba-gen"], 420, "85,15,45,6")}
JUDGES = {"J1": ("Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", "3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b",
                 '{"enforce_eager": true, "max_num_batched_tokens": 4096, "max_num_seqs": 32}'),
          "J2": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "fb3313d27dd71163eb24636a1845883489b542f2", "{}")}
# condition -> (prompt variant, evidence); CL is judged and NLI-checked against the gold passages (nothing else exists)
CONDITIONS = {"B": ("P1", EVJ), "CL": ("PC", "none"), "BA": ("P2", EVJ)}  # Stage 1 priority order


def generators() -> dict:
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/results/phase2b/select/out/gen/S_*_P1/meta.json")):
        m = json.load(open(f)); out[m["name"][2:-3]] = (m["model"], m["model_revision"], m["tp"], m["load_s"], m["gen_s"] / m["n_turns"])
    return out


def judge_step(j, systems, evidence, suffix="", more=()):
    model, rev, engine = JUDGES[j]
    return (["scripts/p2b_judge.py", "--data", "{DATA}", "--out", f"{{OUT}}/{j}{suffix}", "--judge", model,
             "--revision", rev, "--tp", "2", "--engine", engine, "--systems", *systems]
            + (["--evidence", *evidence] if evidence else []) + list(more))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "gen", "eval", "j1", *SESSIONS]); ap.add_argument("--owner", required=True)
    ap.add_argument("--git", required=True); ap.add_argument("--generator", default="")
    a = ap.parse_args()
    gens = generators()
    assert len(gens) == 3, gens
    assert a.stage == "pilot" or a.stage in SESSIONS, "the combined Stage 1 notebooks are replaced by one session per condition (AMENDMENT_2_STAGE1.md)"
    assert a.generator in gens, f"--generator must be the Phase 2B winner, one of {sorted(gens)}"
    use = {a.generator: gens[a.generator]}
    conds = PILOT_CONDITIONS if a.stage == "pilot" else [a.stage.split("-")[0].upper()] if a.stage in SESSIONS else CONDITIONS
    pre = "PL" if a.stage == "pilot" else "C"
    names = {(g, c): f"{pre}_{g}_{c}" for g in use for c in conds}
    here = a.stage in ("pilot", "gen") or a.stage in SESSIONS and not a.stage.endswith("-judge")  # answers in this session's output, else in the gen notebook's (mounted input)
    ans = {n: f"{n}={{OUT}}/gen/{n}/answers.jsonl" if here else f"{n}=gen/{n}/answers.jsonl" for n in names.values()}
    rag = [n for (g, c), n in names.items() if c != "CL"]
    ev = [f"{n}={EV}" for n in rag]
    jobs = [{"name": n, "model": use[g][0], "revision": use[g][1], "tp": use[g][2], "variant": CONDITIONS[c][0],
             "method": "plain", "evidence": CONDITIONS[c][1], "folds": [0] if a.stage == "pilot" else [1, 2, 3, 4],
             "passage_tokens": 24000, "max_tokens": 400,
             **({"turns": "results/phase2c/pilot_generate.json"} if a.stage == "pilot" else {})}
            for (g, c), n in names.items()]
    gen = [["scripts/p2b_generate.py", "--data", "{DATA}", "--out", "{OUT}/gen", "--jobs", json.dumps(jobs)]]
    metrics = [  # B/BA against their own top-5 (the official faithfulness wording), CL against gold (it has nothing else)
               ["scripts/p2b_metrics.py", "--data", "{DATA}", "--out", "{OUT}/metrics", "--systems", *ans.values(), "--evidence", *ev],
               # one common yardstick for hallucination across B, BA and CL: NLI support against the gold passages
               ["scripts/p2b_metrics.py", "--data", "{DATA}", "--out", "{OUT}/metrics_vs_gold", "--no_bertscore",
                "--systems", *[ans[n] for n in rag]]]
    oracle = [f"ORACLE_{a.generator}={{CODE}}/results/phase2b/select/out/gen/S_{a.generator}_P1/answers.jsonl"]
    steps = {
        # pilot judging only shows that the judges run on top-5 prompts and measures their throughput: 40 turns suffice
        "pilot": gen + [judge_step("J1", list(ans.values()), ev, more=("--keys", PJ, "--require_all")),
                        judge_step("J2", [ans[n] for n in rag], ev, more=("--keys", PJ, "--require_all"))] + metrics[::-1],  # the gold-passage (hallucination) check first: the last step is the one a short session loses
        "gen": gen,
        "eval": metrics + [judge_step("J2", [ans[n] for n in rag], ev), judge_step("J2", oracle, [], "_drift", ("--limit", "100"))],
        "j1": [judge_step("J1", list(ans.values()), ev), judge_step("J1", oracle, [], "_drift", ("--limit", "100"))],
    }
    drift = lambda j: judge_step(j, oracle, [], "_drift", ("--limit", "100"))
    steps["b-gen"] = steps["ba-gen"] = gen + metrics[::-1]
    steps["b-judge"] = steps["ba-judge"] = [judge_step("J1", list(ans.values()), ev), drift("J1"), judge_step("J2", [ans[n] for n in rag], ev), drift("J2")]
    steps["cl"] = gen + metrics[:1] + [judge_step("J1", list(ans.values()), []), drift("J1")]
    steps = steps[a.stage]
    slug = f"reteco-p2c-{a.stage}"
    d = f"{ROOT}/notebooks/kaggle/{slug}"; os.makedirs(d, exist_ok=True)
    json.dump(steps, open(f"{d}/steps.json", "w"), indent=1)
    cmd = [sys.executable, f"{HERE}/make_p2b_kernel.py", slug, "--steps", f"{d}/steps.json", "--keep_going", "--owner", a.owner, "--git", a.git]
    if a.stage in SESSIONS:
        src, cap, need = SESSIONS[a.stage]; assert len(need.split(",")) == len(steps)
        # the guard counts two charged hours per wall hour, so its budget is set not to cut below the session cap
        cmd += ["--budget_gpu_hours", str(cap / 30), "--session_cap_min", str(cap), "--need_min", need] + (["--sources", ",".join(src)] if src else [])
    elif not here:
        cmd += ["--sources", "reteco-p2c-gen"]
    if a.stage == "pilot":
        need = pilot_need_min(*gens[a.generator][3:])
        assert len(steps) == len(need.split(",")); print("pilot step minimum minutes:", need)
        cmd += ["--budget_gpu_hours", str(PILOT_BUDGET_H), "--session_cap_min", str(PILOT_CAP_MIN), "--target_min", str(PILOT_TARGET_MIN), "--need_min", need]
    subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
