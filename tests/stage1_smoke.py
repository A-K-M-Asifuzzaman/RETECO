"""End-to-end smoke test of the built Stage 1 notebooks on a laptop with stand-in models (tests/fake_gpu): b-gen, then b-judge on
its output, and cl beside them, all 1,669 turns; then the real Stage 1 analysis reads the three sessions. The scores are meaningless.
usage: stage1_smoke.py WORKDIR [--repo URL_OR_PATH]   (WORKDIR must not exist; about five minutes)"""
import json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
W = os.path.abspath(sys.argv[1]); REPO = sys.argv[sys.argv.index("--repo") + 1] if "--repo" in sys.argv else ""
G = "C_granite42_8b_"


def run(s):
    d = f"{W}/{s}"; os.makedirs(d); c = json.load(open(f"{ROOT}/notebooks/kaggle/reteco-p2c-{s}/reteco-p2c-{s}.ipynb"))["cells"][0]["source"]
    for a, b in (("    setup([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements/kaggle_p2b.txt'])\n", ""), ("'/tmp/reteco_v1.1'", f"'{d}/data'"),
                 ("'/kaggle/working/out'", f"'{d}/out'"), ("'/tmp/reteco-code'", f"'{d}/code'"), *([("'https://github.com/A-K-M-Asifuzzaman/RETECO.git'", repr(REPO))] if REPO else [])):
        assert c.count(a) == 1, a; c = c.replace(a, b)
    if s.endswith("-judge"):  # Kaggle mounts the earlier session under /kaggle/input
        assert c.count(f"B=gen/{G}B/") == 2; c = c.replace(f"B=gen/{G}B/", f"B={W}/b-gen/out/gen/{G}B/")
    open(f"{d}/cell.py", "w").write(c)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KAGGLE", "HF_"))} | {"PYTHONPATH": f"{HERE}/fake_gpu", "HF_HOME": f"{d}/hf",
           "HF_HUB_DISABLE_PROGRESS_BARS": "1", "FAKE_MODE": "ok", "FAKE_LOG": f"{d}/prompts.jsonl", "OMP_NUM_THREADS": "2"}
    t = time.time(); r = subprocess.run([sys.executable, "cell.py"], cwd=d, env=env, stdout=open(f"{d}/run.log", "w"), stderr=subprocess.STDOUT)
    m = json.load(open(f"{d}/out/session_meta.json")); assert r.returncode == 0 and m["complete"], (s, m["step_results"], open(f"{d}/run.log").read()[-1500:])
    b = m["budget"]; assert b["work_stop_min"] == b["session_cap_min"] - 13, b
    print(f"{s}: ok ({time.time() - t:.0f} s), work stops at minute {b['work_stop_min']:.0f}", flush=True); return m["code_commit"]


os.makedirs(W)
with ThreadPoolExecutor(2) as ex:
    cl = ex.submit(run, "cl"); commit = run("b-gen"); assert run("b-judge") == commit == cl.result()
files = subprocess.run(["find", f"{W}/b-gen/data", "-name", "*_dev*", "-o", "-name", "*_test*"], capture_output=True, text=True).stdout; assert not files, files
for s, want in (("b-gen", "P1"), ("cl", "PC")):
    m = json.load(open(f"{W}/{s}/out/gen/{G}{s[:-4].upper() if s != 'cl' else 'CL'}/meta.json")); assert (m["variant"], m["n_turns"], m["model_revision"][:8]) == (want, 1669, "a7042144"), m
r = subprocess.run([sys.executable, f"{ROOT}/scripts/p2c_stage1_analyze.py", "--out_dirs", *[f"{W}/{s}/out" for s in ("b-gen", "b-judge", "cl")], "--commit", commit,
                    "--oracle_judge", f"{ROOT}/results/phase2b/judge_s/out", "--systems", "B", "CL", "--out", f"{W}/analysis.json"], capture_output=True, text=True)
assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
a = json.load(open(f"{W}/analysis.json")); assert not a.get("problems"), a["problems"][:5]
print("stage1_smoke: ok at", commit, "; analysis:", list(a))
