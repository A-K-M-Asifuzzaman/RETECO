"""Build the Phase 2C Kaggle notebooks (docs/phase2c/EXECUTION_PLAN.md) for one Kaggle account at one pinned commit.

  pilot  fold 0, the registered stratified sample (results/phase2c/pilot_generate.json, 120 turns; judges on the
         40-turn subset pilot_judge.json), all three Phase 2B finalists: feasibility, P2 wording, abstention phrase list.
         Its scores never choose the generator. Steps in gate order (generate, J1, J2, then metrics) under a charged
         budget of 3.5 GPU-hours and an 80-minute session cap (scripts/budget_guard.py).
  gen    folds 1-4, the Phase 2B winner only (--generator): B, BA (abstention) and CL (closed book), then metrics.
  eval   metrics, J2 on B/BA, and a 100-turn J2 re-judge of the winner's Phase 2B answers (judge drift check).
  j1     J1 on B/BA/CL, and the same 100-turn J1 drift check.
         (eval and j1 both read the gen notebook's output; each fits well inside Kaggle's 12-hour session limit.)
Generators and their pinned revisions come from the Phase 2B selection run (results/phase2b/select/out/gen/*/meta.json),
so 2C uses exactly the 2B weights. No step reads dev or test.
usage: p2c_build.py STAGE --owner KAGGLE_USER --git COMMIT [--generator qwen35_9b|granite42_8b|qwen35_4b]"""
import argparse, glob, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/.."
EV = "{CODE}/results/phase2c/evidence/train_oof_top5.json"
EVJ = "results/phase2c/evidence/train_oof_top5.json"  # generation jobs take paths from the repo root
PJ = "{CODE}/results/phase2c/pilot_judge.json"
# pilot budget (research lead, 22 Dec 2026): 3.5 charged GPU-hours, whole T4 x2 session at most 80 minutes
PILOT_BUDGET_H, PILOT_CAP_MIN = 3.5, 80
# minimum minutes for a pilot step to finish, from Phase 2B sessions on the same machine (lower bounds, not estimates):
# generate: first model group (granite) load 253 s + 120 B turns at 3.8 s/turn; J1: load with download 926 s + 1,800
# prompts at <= 1.5/s; J2: load 296 s + 1,200 prompts at <= 3.4/s; metrics: no 2B GPU measurement, 10 and 5 assumed.
# Judging writes nothing until its single batch ends, so a judge that cannot finish is not started.
PILOT_NEED_MIN = "12,35,11,10,5"
JUDGES = {"J1": ("Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", "3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b",
                 '{"enforce_eager": true, "max_num_batched_tokens": 4096, "max_num_seqs": 32}'),
          "J2": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "fb3313d27dd71163eb24636a1845883489b542f2", "{}")}
# condition -> (prompt variant, evidence); CL is judged and NLI-checked against the gold passages (nothing else exists)
CONDITIONS = {"B": ("P1", EVJ), "CL": ("PC", "none"), "BA": ("P2", EVJ)}  # Stage 1 priority order


def generators() -> dict:
    out = {}
    for f in sorted(glob.glob(f"{ROOT}/results/phase2b/select/out/gen/S_*_P1/meta.json")):
        m = json.load(open(f)); out[m["name"][2:-3]] = (m["model"], m["model_revision"], m["tp"])
    return out


def judge_step(j, systems, evidence, suffix="", more=()):
    model, rev, engine = JUDGES[j]
    return (["scripts/p2b_judge.py", "--data", "{DATA}", "--out", f"{{OUT}}/{j}{suffix}", "--judge", model,
             "--revision", rev, "--tp", "2", "--engine", engine, "--systems", *systems]
            + (["--evidence", *evidence] if evidence else []) + list(more))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "gen", "eval", "j1"]); ap.add_argument("--owner", required=True)
    ap.add_argument("--git", required=True); ap.add_argument("--generator", default="")
    a = ap.parse_args()
    gens = generators()
    assert len(gens) == 3, gens
    # Stage 1 has no approved charged-GPU budget yet: no unguarded Stage 1 notebook can be built
    assert a.stage == "pilot", "Stage 1 notebooks need a separately approved budget (EXECUTION_PLAN.md section 6)"
    if a.stage != "pilot":
        assert a.generator in gens, f"--generator must be the Phase 2B winner, one of {sorted(gens)}"
    use = gens if a.stage == "pilot" else {a.generator: gens[a.generator]}
    pre = "PL" if a.stage == "pilot" else "C"
    names = {(g, c): f"{pre}_{g}_{c}" for g in use for c in CONDITIONS}
    here = a.stage in ("pilot", "gen")  # answers in this session's output, else in the gen notebook's (mounted input)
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
        "pilot": gen + [judge_step("J1", list(ans.values()), ev, more=("--keys", PJ)),
                        judge_step("J2", [ans[n] for n in rag], ev, more=("--keys", PJ))] + metrics,
        "gen": gen,
        "eval": metrics + [judge_step("J2", [ans[n] for n in rag], ev), judge_step("J2", oracle, [], "_drift", ("--limit", "100"))],
        "j1": [judge_step("J1", list(ans.values()), ev), judge_step("J1", oracle, [], "_drift", ("--limit", "100"))],
    }[a.stage]
    slug = f"reteco-p2c-{a.stage}"
    d = f"{ROOT}/notebooks/kaggle/{slug}"; os.makedirs(d, exist_ok=True)
    json.dump(steps, open(f"{d}/steps.json", "w"), indent=1)
    cmd = [sys.executable, f"{HERE}/make_p2b_kernel.py", slug, "--steps", f"{d}/steps.json", "--keep_going", "--owner", a.owner, "--git", a.git]
    if not here:
        cmd += ["--sources", "reteco-p2c-gen"]
    if a.stage == "pilot":
        assert len(steps) == len(PILOT_NEED_MIN.split(","))
        cmd += ["--budget_gpu_hours", str(PILOT_BUDGET_H), "--session_cap_min", str(PILOT_CAP_MIN), "--need_min", PILOT_NEED_MIN]
    subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
