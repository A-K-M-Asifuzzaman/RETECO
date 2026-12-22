"""End-to-end smoke test of the built pilot notebook on a laptop, without GPU or model weights (about two minutes).
The notebook's own cell is executed: pinned clone, train-only download, hash check, then the real generate, judge and
metrics scripts on the real 120 turns. Changed for the test: no pip install, local folders, and stand-ins for vLLM, BERTScore
and the NLI weights (tests/fake_gpu). The scores it produces are meaningless and are deleted.
Scenarios: ok; ba_crash (generation dies between B and BA); gen_crash; j1_hang (work stop hits during J1); bad_commit.
usage: pilot_smoke.py WORKDIR [--repo URL_OR_PATH] [--only NAME]   (WORKDIR must not exist)"""
import glob, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, f"{ROOT}/src"); sys.path.insert(0, f"{ROOT}/scripts")
W = os.path.abspath(sys.argv[1]); REPO = sys.argv[sys.argv.index("--repo") + 1] if "--repo" in sys.argv else ""
NB = f"{ROOT}/notebooks/kaggle/reteco-p2c-pilot/reteco-p2c-pilot.ipynb"
CELL = json.load(open(NB))["cells"][0]["source"]; COMMIT = re.search(r"\nGIT, BUDGET_H.*? = '([0-9a-f]{40})'", CELL).group(1)
B, BA = "PL_granite42_8b_B", "PL_granite42_8b_BA"


def sub1(s, a, b):
    assert s.count(a) == 1, a; return s.replace(a, b)


def run(mode):
    d = f"{W}/{mode}"; os.makedirs(d)
    c = sub1(CELL, "    setup([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements/kaggle_p2b.txt'])\n", "")
    for a, b in (("'/tmp/reteco_v1.1'", f"'{d}/data'"), ("'/kaggle/working/out'", f"'{d}/out'"), ("'/tmp/reteco-code'", f"'{d}/code'")):
        c = sub1(c, a, b)
    if REPO: c = sub1(c, "'https://github.com/A-K-M-Asifuzzaman/RETECO.git'", repr(REPO))
    if mode == "bad_commit": c = c.replace(COMMIT, "0" * 40)
    if mode == "j1_hang":  # the pilot's schedule in miniature: the work stop falls 20 s into J1
        c = sub1(c, "DEADLINE = T0 + 60 * STOP_MIN if BUDGET_H else float('inf')\n", "DEADLINE = T0 + 100\n"); c = re.sub(r"(STEPS, NEED = .*), \[[\d., ]+\]\n", r"\1, [0.0] * 5\n", c)
    open(f"{d}/cell.py", "w").write(c)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KAGGLE", "HF_"))} | {
        "PYTHONPATH": f"{HERE}/fake_gpu", "HF_HOME": f"{d}/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "FAKE_MODE": mode, "FAKE_LOG": f"{d}/prompts.jsonl", "OMP_NUM_THREADS": "2"}
    t = time.time(); r = subprocess.run([sys.executable, "cell.py"], cwd=d, env=env, stdout=open(f"{d}/run.log", "w"), stderr=subprocess.STDOUT)
    rep = subprocess.run([sys.executable, f"{ROOT}/scripts/p2c_pilot_report.py", "--out_dir", f"{d}/out", "--commit", COMMIT, "--out", f"{d}/report.json"], capture_output=True, text=True)
    assert rep.returncode == 0, (mode, rep.stderr[-1500:], open(f"{d}/run.log").read()[-1500:])
    return {"rc": r.returncode, "s": round(time.time() - t), "meta": json.load(open(f"{d}/out/session_meta.json")), "report": json.load(open(f"{d}/report.json")),
            "log": [json.loads(x) for x in open(f"{d}/prompts.jsonl")] if os.path.exists(f"{d}/prompts.jsonl") else []}


def rcs(r): return [x["rc"] for x in r["meta"]["step_results"]]


def check_ok(r):
    d = f"{W}/ok"; g = r["report"]["gates"]
    assert r["rc"] == 0 and rcs(r) == [0] * 5 and r["meta"]["complete"] and r["meta"]["code_commit"] == COMMIT, (rcs(r), open(f"{d}/run.log").read()[-1500:])
    assert {k: g[k] for k in ("G1", "G2", "G3", "G5")} == dict.fromkeys(("G1", "G2", "G3", "G5"), "PASS") and g["G4"].startswith("PENDING"), (g, r["report"]["problems"])
    assert r["report"]["rerun_needed"] == [] and r["report"]["status"].startswith("INCOMPLETE")  # G4 is a human decision
    assert r["report"]["verdict"]["decision"] == "CONDITIONAL PASS" and not r["report"]["verdict"]["incomplete_run"], r["report"]["verdict"]
    b = r["meta"]["budget"]; assert (b["work_stop_min"], b["emergency_exit_min"], b["session_cap_min"]) == (87, 95, 105)
    for f in ("session_progress.json", "pip_freeze.txt"): assert os.path.getsize(f"{d}/out/{f}") > 0
    # exact weights and engines
    eng = [(x["engine"]["model"], x["engine"]["revision"], x["engine"]["tensor_parallel_size"], x["engine"]["seed"]) for x in r["log"] if "engine" in x]
    assert eng == [("ibm-granite/granite-4.2-8b", "a7042144125ce5ae64f89610e8289647fc000b9a", 2, 0),
                   ("Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", "3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b", 2, 0),
                   ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "fb3313d27dd71163eb24636a1845883489b542f2", 2, 0)], eng
    # isolation: only train files on disk; generation prompts hold the registered top 5 and no label
    files = [os.path.relpath(f, f"{d}/data") for f in glob.glob(f"{d}/data/track2_recor/**", recursive=True) if os.path.isfile(f)]
    assert len(files) == 33 and all(re.search(r"/(benchmark_train\.json|qrels_train\.txt|documents\.jsonl)$", f) for f in files), files[:5]
    from reteco.gen import load_turns, prompt, with_evidence
    keys = json.load(open(f"{ROOT}/results/phase2c/pilot_generate.json")); ev = json.load(open(f"{ROOT}/results/phase2c/evidence/train_oof_top5.json"))
    T = {f"{t.domain}/{t.tid}": t for dom in sorted({k.split("/")[0] for k in keys}) for t in load_turns(f"{d}/data", dom, "train")}
    T = [t for k, t in T.items() if k in set(keys)]; E = with_evidence(f"{d}/data", T, ev)
    G = [x for x in r["log"] if x.get("sampling", {}).get("max_tokens") == 400]; J = [x for x in r["log"] if x.get("sampling", {}).get("max_tokens") == 3]
    assert len(G) == 240 and len(J) == 800 and all(x["sampling"]["temperature"] == 0 for x in G + J)
    got = {c: {x["msgs"][-1]["content"] for x in G if x["call"] == c} for c in (1, 2)}; differ = 0
    for t, e in zip(T, E):
        p = {c: prompt(e, v)[-1]["content"] for c, v in ((1, "P1"), (2, "P2"))}
        assert p[1] in got[1] and p[2] in got[2], (t.domain, t.tid)
        n = next((i for i, (x, y) in enumerate(zip(p[1], p[2])) if x != y), 0); assert p[1][:n].count("Current question") == 1  # B and BA differ only in the instruction
        ref = " ".join(t.reference.split())
        assert ref not in " ".join(p[1].split()) or ref in " ".join(t.history.split()), ("reference answer in the prompt", t.domain, t.tid)
        gone = set(t.doc_ids) - set(ev[f"{t.domain}/{t.tid}"])
        for gid, txt in zip(t.doc_ids, t.passages):
            if gid in gone and len(txt) > 200 and not any(txt[:200] in x for x in e.passages):
                assert txt[:200] not in p[1], ("unretrieved gold passage in the prompt", t.domain, t.tid); differ += 1
    # the report notices damage and never upgrades it
    def damaged(name, f):
        q = f"{W}/dmg_{name}"; shutil.copytree(f"{d}/out", q); f(q)
        subprocess.run([sys.executable, f"{ROOT}/scripts/p2c_pilot_report.py", "--out_dir", q, "--commit", COMMIT, "--out", f"{q}/r.json"], check=True, capture_output=True)
        return json.load(open(f"{q}/r.json"))
    def edit(path, fn):
        def go(q): s = open(f"{q}/{path}").read(); open(f"{q}/{path}", "w").write(fn(s))
        return go
    cases = {"answer_lost": (edit(f"gen/{BA}/answers.jsonl", lambda s: "".join(s.splitlines(True)[:-1])), "G1", "FAIL"),
             "other_weights": (edit(f"gen/{B}/meta.json", lambda s: s.replace("a7042144", "deadbeef")), "G1", "FAIL"),
             "other_commit": (edit("session_meta.json", lambda s: s.replace(COMMIT, "1" * 40)), "G1", "FAIL"),
             "emergency": (lambda q: open(f"{q}/emergency_stop.json", "w").write("{}"), "G1", "FAIL"),
             "invalid_scores": (edit(f"J2/{B}.scores.jsonl", lambda s: re.sub(r'"completeness": \d(?=[,}])', '"completeness": null', s, count=3)), "G3", "FAIL"),
             "cut_mid_write": (edit(f"J1/{BA}.scores.jsonl", lambda s: s[:-60]), "G3", "NOT TESTED"),
             "judge_missing": (lambda q: os.remove(f"{q}/J1/{BA}.scores.jsonl"), "G3", "NOT TESTED")}
    with ThreadPoolExecutor(3) as ex:
        for (n, (_, gate, want)), x in zip(cases.items(), ex.map(lambda kv: damaged(kv[0], kv[1][0]), cases.items())):
            assert x["gates"][gate] == want and x["status"].startswith("INCOMPLETE") and x["verdict"]["decision"] == "FAIL", (n, x["gates"], x["problems"])
    from p2c_pilot_report import verdict
    P = dict.fromkeys(("G1", "G2", "G3", "G5", "G4"), "PASS"); D = lambda more={}, miss=[]: verdict(P | more, miss, False)["decision"]
    assert (D(), D({"G5": "NOT TESTED"}), D({}, ["missing: x"]), D({"G4": "FAIL"}), D({"G5": "FAIL"}), D({"G3": "NOT TESTED"})) == ("PASS", "CONDITIONAL PASS", "CONDITIONAL PASS", "FAIL", "FAIL", "FAIL")
    return f"240 generation prompts rebuilt and identical, {differ} unretrieved gold passages confirmed absent, 800 judge prompts, 7 kinds of damage caught"


def check_ba_crash(r):
    assert rcs(r)[1] != 0 and rcs(r)[2] != 0 and not r["meta"]["complete"], rcs(r)
    assert sum("engine" in x for x in r["log"]) == 1, "a judge was loaded although BA is missing"
    assert len(open(f"{W}/ba_crash/out/gen/{B}/answers.jsonl").read().splitlines()) == 120, "B's answers were lost"
    assert r["report"]["gates"]["G1"] == "FAIL" and f"generate {BA}" in r["report"]["rerun_needed"] and f"generate {B}" not in r["report"]["rerun_needed"]
    return "B's 120 answers kept, no judge loaded, reported incomplete"


def check_gen_crash(r):
    assert sum("engine" in x for x in r["log"]) <= 2 and not any("35B" in x["engine"]["model"] or "mistral" in x["engine"]["model"] for x in r["log"] if "engine" in x)
    assert not r["meta"]["complete"] and r["report"]["gates"]["G1"] == "FAIL" and all(rcs(r)[1:]), rcs(r)
    return f"no judge loaded (steps {rcs(r)}), reported incomplete"


def check_j1_hang(r):
    assert rcs(r) == [0, "killed_budget"] + ["not_started_budget"] * 3, rcs(r)
    for x in r["log"]:
        if "hang" in x: assert subprocess.run(["ps", "-p", str(x["hang"])], capture_output=True).returncode == 1, "hung judge still alive"
    assert all(len(open(f"{W}/j1_hang/out/gen/{s}/answers.jsonl").read().splitlines()) == 120 for s in (B, BA))
    assert r["report"]["gates"]["G3"] == "NOT TESTED" and f"J1 on {B}" in r["report"]["rerun_needed"]
    return "J1 ended at the work stop, later steps refused, all 240 answers kept, reported incomplete"


def check_bad_commit(r):
    assert r["rc"] != 0 and r["meta"]["step_results"] == [] and r["meta"]["returncode"] == "incomplete" and not r["log"]
    return "stopped in set-up, nothing ran, metadata saved"


if __name__ == "__main__":
    os.makedirs(W); C = {k[6:]: v for k, v in globals().items() if k.startswith("check_")}
    if "--only" in sys.argv: C = {k: v for k, v in C.items() if k == sys.argv[sys.argv.index("--only") + 1]}
    bad = 0
    with ThreadPoolExecutor(4) as ex:
        for m, f in {m: ex.submit(run, m) for m in C}.items():
            try:
                r = f.result(); print(f"{m}: ok ({r['s']} s): {C[m](r)}", flush=True)
            except Exception as e:
                bad += 1; print(f"{m}: FAILED: {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print("pilot_smoke:", "FAILED" if bad else f"ok at {COMMIT}"); sys.exit(bool(bad))
