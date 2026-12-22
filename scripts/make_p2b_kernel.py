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
{CODE} in step args is the code directory."""
import json, os, sys

OWNER, GIT = "asifzaman2743", ""
for flag in ("--owner", "--git"):
    if flag in sys.argv:
        i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]
        OWNER, GIT = (v, GIT) if flag == "--owner" else (OWNER, v)
slug = sys.argv[1]
sources, keep_going = [], "--keep_going" in sys.argv
if keep_going:
    sys.argv.remove("--keep_going")
if "--sources" in sys.argv:
    i = sys.argv.index("--sources"); sources = [f"{OWNER}/{k}" for k in sys.argv[i + 1].split(",")]; del sys.argv[i:i + 2]
steps = json.load(open(sys.argv[3])) if sys.argv[2] == "--steps" else [sys.argv[2:]]
cell = """import glob, hashlib, json, os, subprocess, sys, threading, time
T0, GIT = time.time(), """ + repr(GIT) + """
if GIT:  # public repository at a pinned commit; the commit is checked, not trusted
    CODE = '/tmp/reteco-code'
    subprocess.run(['git', 'clone', '-q', 'https://github.com/A-K-M-Asifuzzaman/RETECO.git', CODE], check=True)
    subprocess.run(['git', '-C', CODE, 'checkout', '-q', GIT], check=True)
    head = subprocess.run(['git', '-C', CODE, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    assert head == GIT, (head, GIT); open(f'{CODE}/GIT_COMMIT', 'w').write(head)
else:
    CODE = os.path.dirname(glob.glob('/kaggle/input/**/GIT_COMMIT', recursive=True)[0])
DATA, OUT, REV = '/tmp/reteco_v1.1', '/kaggle/working/out', 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
os.makedirs(OUT, exist_ok=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements/kaggle_p2b.txt'], check=True)
from huggingface_hub import snapshot_download
from fnmatch import fnmatch
# a collaborator's notebook (GIT mode) downloads train files and the corpus only: dev and test labels never reach it
PAT = ['track2_recor/*/benchmark_train.json', 'track2_recor/*/qrels_train.txt', 'track2_recor/*/documents.jsonl'] if GIT else ['track2_recor/*']
snapshot_download('DataScience-UIBK/RETECO-SemEval2027', repo_type='dataset', revision=REV, local_dir=DATA, allow_patterns=PAT)
assert not GIT or not glob.glob(f'{DATA}/track2_recor/*/*_dev*'), 'dev files downloaded'
n = 0
for ln in open(f'{CODE}/configs/manifest_v1.1.sha256'):
    h, p = ln.split(maxsplit=1); p = p.strip()[2:]
    if any(fnmatch(p, x) for x in PAT):
        assert hashlib.sha256(open(f'{DATA}/{p}', 'rb').read()).hexdigest() == h, p; n += 1
print('verified', n, 'track2 files', PAT, '; code', open(f'{CODE}/GIT_COMMIT').read().strip(), flush=True)
mem = [0, 0]; stop = threading.Event()
def watch():
    while not stop.is_set():
        x = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()
        for i, v in enumerate(x[:2]): mem[i] = max(mem[i], int(v))
        stop.wait(5)
w = threading.Thread(target=watch); w.start(); t1 = time.time()
STEPS, rc, KEEP, step_rc = """ + repr(steps) + """, 0, """ + repr(keep_going) + """, []
for st in STEPS:
    print('STEP', st, flush=True); s0 = time.time()
    r = subprocess.run([sys.executable, '-u', f'{CODE}/{st[0]}'] + [a.replace('{DATA}', DATA).replace('{OUT}', OUT).replace('{CODE}', CODE) for a in st[1:]]).returncode
    step_rc.append({'rc': r, 'wall_s': round(time.time() - s0)}); rc = rc or r
    if r and not KEEP: break
stop.set(); w.join()
meta = {'code_commit': open(f'{CODE}/GIT_COMMIT').read().strip(), 'steps': STEPS, 'step_results': step_rc, 'returncode': rc,
        'run_wall_s': round(time.time() - t1), 'total_wall_s': round(time.time() - T0), 'gpu_hours': round((time.time() - T0) / 3600, 3),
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
