"""Build a Phase 2B Kaggle notebook that runs one script from the code dataset on a T4 x2 machine.
The notebook installs requirements/kaggle_p2b.txt, downloads only track2_recor at the pinned dataset revision, checks
those files against configs/manifest_v1.1.sha256, runs the script, and records GPU-time and peak memory in
session_meta.json beside the script's output.
usage: make_p2b_kernel.py SLUG SCRIPT [script args...]   (use {DATA} and {OUT} in the args)
       make_p2b_kernel.py SLUG --steps STEPS.json [--sources kernel1,kernel2] [--keep_going]
STEPS.json is a list of [script, arg, ...]; steps run in order and share {OUT}. --sources mounts earlier notebooks'
outputs under /kaggle/input.
--git COMMIT: fetch the code from the public GitHub repository at that exact commit instead of the private code dataset
(for a collaborator's account); --owner USER: the Kaggle account that will own the notebook. Neither needs credentials.
{CODE} in step args is the code directory.
--budget_gpu_hours B [--session_cap_min C] [--need_min m1,m2,...]: a charged-GPU budget (scripts/budget_guard.py). Every
command, set-up included, is killed with its process group at the in-notebook ceiling min(C, 60B/2) minus 10 minutes
for unseen start-up and saving; a step starts only if its minimum time (need_min, minutes, one per step) still fits;
after a kill or a refusal nothing else starts. C defaults to 80 minutes (the research lead's cap for a T4 x2 pilot).
session_meta.json separates wall_hours, estimated_charged_gpu_hours (2 x (wall_hours + 10/60)) and
actual_charged_gpu_hours (null until the account owner reports quota used before and after the run)."""
import json, os, sys

OPT = {"--owner": "asifzaman2743", "--git": "", "--budget_gpu_hours": "0", "--session_cap_min": "80", "--need_min": ""}
for flag in OPT:
    if flag in sys.argv:
        i = sys.argv.index(flag); OPT[flag] = sys.argv[i + 1]; del sys.argv[i:i + 2]
OWNER, GIT, BUDGET, CAP = OPT["--owner"], OPT["--git"], float(OPT["--budget_gpu_hours"]), float(OPT["--session_cap_min"])
slug = sys.argv[1]
sources, keep_going = [], "--keep_going" in sys.argv
if keep_going:
    sys.argv.remove("--keep_going")
if "--sources" in sys.argv:
    i = sys.argv.index("--sources"); sources = [f"{OWNER}/{k}" for k in sys.argv[i + 1].split(",")]; del sys.argv[i:i + 2]
steps = json.load(open(sys.argv[3])) if sys.argv[2] == "--steps" else [sys.argv[2:]]
need = [60 * float(x) for x in OPT["--need_min"].split(",")] if OPT["--need_min"] else [0.0] * len(steps)
assert len(need) == len(steps), (len(need), len(steps))
GUARD = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "budget_guard.py")).read()
cell = "import glob, hashlib, json, os, subprocess, sys, threading, time\nT0 = time.time()\n" + GUARD + """
GIT, BUDGET_H, CAP_MIN, KEEP = """ + f"{GIT!r}, {BUDGET!r}, {CAP!r}, {keep_going!r}" + """
STEPS, NEED = """ + f"{steps!r}, {need!r}" + """
W_MIN = ceiling_min(BUDGET_H, CAP_MIN) if BUDGET_H else None
DEADLINE = T0 + 60 * (W_MIN - FINAL_MIN) if BUDGET_H else float('inf')
DATA, OUT, REV = '/tmp/reteco_v1.1', '/kaggle/working/out', 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
os.makedirs(OUT, exist_ok=True)
SETUP, step_rc, mem, stop, CODE = [], [], [0, 0], threading.Event(), '/tmp/reteco-code'
def watch():
    while not stop.is_set():
        x = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()
        for i, v in enumerate(x[:2]): mem[i] = max(mem[i], int(v))
        stop.wait(5)
def setup(cmd):  # set-up time is charged too, so it runs under the same deadline
    r, w = run_guarded(cmd, DEADLINE); SETUP.append({'cmd': ' '.join(cmd[:4])[:100], 'rc': r, 'wall_s': w})
    if r != 0: raise RuntimeError(f'set-up failed: {cmd[:4]} -> {r}')
threading.Thread(target=watch, daemon=True).start()
try:
    if GIT:  # public repository at a pinned commit; the commit is checked, not trusted
        setup(['git', 'clone', '-q', 'https://github.com/A-K-M-Asifuzzaman/RETECO.git', CODE])
        setup(['git', '-C', CODE, 'checkout', '-q', GIT])
        head = subprocess.run(['git', '-C', CODE, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        assert head == GIT, (head, GIT); open(f'{CODE}/GIT_COMMIT', 'w').write(head)
    else:
        CODE = os.path.dirname(glob.glob('/kaggle/input/**/GIT_COMMIT', recursive=True)[0])
    setup([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements/kaggle_p2b.txt'])
    from fnmatch import fnmatch
    # a collaborator's notebook (GIT mode) downloads train files and the corpus only: dev and test labels never reach it
    PAT = ['track2_recor/*/benchmark_train.json', 'track2_recor/*/qrels_train.txt', 'track2_recor/*/documents.jsonl'] if GIT else ['track2_recor/*']
    setup([sys.executable, '-c', 'import sys; from huggingface_hub import snapshot_download; snapshot_download("DataScience-UIBK/RETECO-SemEval2027", '
           'repo_type="dataset", revision=sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:])', REV, DATA, *PAT])
    assert not GIT or not glob.glob(f'{DATA}/track2_recor/*/*_dev*'), 'dev files downloaded'
    n = 0
    for ln in open(f'{CODE}/configs/manifest_v1.1.sha256'):
        h, p = ln.split(maxsplit=1); p = p.strip()[2:]
        if any(fnmatch(p, x) for x in PAT):
            assert hashlib.sha256(open(f'{DATA}/{p}', 'rb').read()).hexdigest() == h, p; n += 1
    print('verified', n, 'track2 files', PAT, '; code', open(f'{CODE}/GIT_COMMIT').read().strip(), '; ceiling', W_MIN, 'min', flush=True)
    sub = lambda a: a.replace('{DATA}', DATA).replace('{OUT}', OUT).replace('{CODE}', CODE)
    step_rc = run_steps([[sys.executable, '-u', f'{CODE}/{st[0]}'] + [sub(a) for a in st[1:]] for st in STEPS], NEED, DEADLINE, KEEP)
finally:
    stop.set(); wall = time.time() - T0
    rc = next((r['rc'] for r in step_rc if r['rc'] != 0), 0) if len(step_rc) == len(STEPS) else 'set-up incomplete'
    meta = {'code_commit': open(f'{CODE}/GIT_COMMIT').read().strip() if os.path.exists(f'{CODE}/GIT_COMMIT') else None,
            'steps': STEPS, 'setup_results': SETUP, 'step_results': step_rc, 'returncode': rc, 'complete': rc == 0,
            'wall_hours': round(wall / 3600, 3), 'estimated_charged_gpu_hours': charged_estimate(wall),
            'actual_charged_gpu_hours': None,  # quota used after - before, reported by the account owner
            'charge_model': {'gpus': GPUS, 'unseen_min': UNSEEN_MIN, 'formula': 'gpus * (wall_hours + unseen_min / 60)'},
            'budget': {'charged_gpu_hours': BUDGET_H, 'session_cap_min': CAP_MIN, 'notebook_ceiling_min': W_MIN,
                       'final_min': FINAL_MIN, 'need_s': NEED} if BUDGET_H else None,
            'peak_gpu_mem_mib': mem}
    json.dump(meta, open(f'{OUT}/session_meta.json', 'w'), indent=1); print(meta, flush=True)
assert rc == 0 or KEEP"""
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell}],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
k = f"notebooks/kaggle/{slug}"; os.makedirs(k, exist_ok=True)
json.dump(nb, open(f"{k}/{slug}.ipynb", "w"), indent=1)
json.dump({"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": [] if GIT else [f"{OWNER}/reteco-code"], "competition_sources": [], "kernel_sources": sources, "model_sources": []},
          open(f"{k}/kernel-metadata.json", "w"), indent=1)
print("wrote", k)
