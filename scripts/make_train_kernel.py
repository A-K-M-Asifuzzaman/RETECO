"""Build the Phase 1B Kaggle training job: private inputs dataset + a notebook that runs a queue of units on both T4s.
usage: make_train_kernel.py UNITS.json [--done DIR] [--max_session_s S]
With --max_session_s, no unit starts after S minus the slowest unit wall time seen so far (or 2,400 s before any),
and running units are killed at S, so the session cannot run past the budget.
UNITS.json: [{"unit": "mini_A_f0", "args": ["--arm", "A", "--fold", "0", ...]}, ...], longest first.
Resume: units whose DONE marker exists under --done (outputs downloaded from earlier sessions) are shipped in the
inputs dataset and skipped. Each unit is a subprocess pinned to one GPU; two workers pull from one queue.
The kernel validates every unit (DONE count = held-out topics, meta, run files) and prints no metric."""
import glob, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.evaluation import read_run, write_run
OWNER, DS, K = "asifzaman2743", "reteco-p1b-inputs", 100
SLUG = sys.argv[sys.argv.index("--slug") + 1] if "--slug" in sys.argv else "reteco-p1b-train"
units = json.load(open(sys.argv[1])); done = sys.argv[sys.argv.index("--done") + 1] if "--done" in sys.argv else None
MAX_S = int(sys.argv[sys.argv.index("--max_session_s") + 1]) if "--max_session_s" in sys.argv else 10 ** 9
d = f"dist/{DS}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(f"{d}/negatives")
for f in glob.glob("results/phase1b/negatives/arms_2a_*"): shutil.copy(f, f"{d}/negatives/")
TR = "track2_recor"
for dom in sorted(os.listdir(f"results/phase1b/first_stage_oof/{TR}")):
    r = read_run(f"results/phase1b/first_stage_oof/{TR}/{dom}/run_2a_fs_oof_train.trec"); os.makedirs(f"{d}/first_stage_oof/{TR}/{dom}")
    write_run(f"{d}/first_stage_oof/{TR}/{dom}/run_2a_fs_oof_train.trec", {t: sorted(s, key=s.get, reverse=True) for t, s in r.items()}, "2a_fs_oof", K)
if done:
    for m in glob.glob(f"{done}/*/DONE"):
        u = os.path.dirname(m); shutil.copytree(u, f"{d}/done/{os.path.basename(u)}", ignore=shutil.ignore_patterns("model"))
json.dump(units, open(f"{d}/units.json", "w"), indent=1)
json.dump({"title": DS, "id": f"{OWNER}/{DS}", "licenses": [{"name": "other"}]}, open(f"{d}/dataset-metadata.json", "w"))
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = [code("""import glob, hashlib, json, os, platform, queue, shutil, subprocess, sys, threading, time
T0 = time.time()
CODE = os.path.dirname(glob.glob('/kaggle/input/**/GIT_COMMIT', recursive=True)[0])
INP = os.path.dirname(glob.glob('/kaggle/input/**/units.json', recursive=True)[0])
NEG = os.path.dirname(glob.glob('/kaggle/input/**/arms_2a_f0.jsonl', recursive=True)[0])
FS = os.path.dirname(glob.glob('/kaggle/input/**/track2_recor', recursive=True)[0])      # Kaggle may flatten folders
IN = '/tmp/p1b_inputs'; os.makedirs(IN, exist_ok=True)
for name, src in (('negatives', NEG), ('first_stage_oof', FS)):
    if not os.path.exists(f'{IN}/{name}'): os.symlink(src, f'{IN}/{name}')
DATA, OUT, REV = '/tmp/reteco_v1.1', '/kaggle/working/p1b', 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements/kaggle_p1b.txt'], check=True)
from huggingface_hub import snapshot_download
snapshot_download('DataScience-UIBK/RETECO-SemEval2027', repo_type='dataset', revision=REV, local_dir=DATA)
for ln in open(f'{CODE}/configs/manifest_v1.1.sha256'):
    h, p = ln.split(maxsplit=1)
    assert hashlib.sha256(open(f'{DATA}/{p.strip()[2:]}', 'rb').read()).hexdigest() == h, p
st = json.load(open(f'{NEG}/arms_2a_stats.json'))
for f, h in st['sha256'].items():
    assert hashlib.sha256(open(f'{NEG}/{f}', 'rb').read()).hexdigest() == h, f
print('dataset and selections verified', flush=True)
UNITS = json.load(open(f'{INP}/units.json')); MAX_S = """ + str(MAX_S) + """
os.makedirs(OUT, exist_ok=True)
for u in glob.glob('/kaggle/input/**/done/*/DONE', recursive=True):
    shutil.copytree(os.path.dirname(u), f'{OUT}/{os.path.basename(os.path.dirname(u))}', dirs_exist_ok=True)
import torch, transformers
meta = {'code_commit': open(f'{CODE}/GIT_COMMIT').read().strip(), 'data_revision': REV, 'python': platform.python_version(),
        'torch': torch.__version__, 'transformers': transformers.__version__, 'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        'units': [u['unit'] for u in UNITS], 'resumed': sorted(os.listdir(OUT)), 'setup_s': round(time.time() - T0)}
print(meta, flush=True)"""),
code("""t1 = time.time(); q = queue.Queue(); [q.put(u) for u in UNITS]; fail, timing, mem, skipped = [], {}, [0, 0], []
def worker(g):
    while True:
        try: u = q.get_nowait()
        except queue.Empty: return
        if os.path.exists(f"{OUT}/{u['unit']}/DONE"): continue
        if time.time() - T0 + max([v['wall_s'] for v in timing.values()] or [2400]) > MAX_S:
            print(f'[gpu{g}] budget: not starting', u['unit'], flush=True); skipped.append(u['unit']); continue
        t = time.time()
        c = [sys.executable, '-u', f'{CODE}/scripts/train_reranker.py', '--data', DATA, '--inputs', IN, '--out', OUT, '--unit', u['unit'], *u['args']]
        p = subprocess.Popen(c, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        killer = threading.Timer(max(1, MAX_S - (time.time() - T0)), p.kill); killer.daemon = True; killer.start()
        tail = []
        for l in p.stdout:
            tail = (tail + [l])[-30:]
            if 'step' in l or 'rror' in l or '"unit"' in l: print(f'[gpu{g}]', l, end='', flush=True)
        rc = p.wait(); killer.cancel()
        if rc: fail.append(u['unit']); print(f'[gpu{g}] FAILED', u['unit'], ''.join(tail), flush=True)
        timing[u['unit']] = {'gpu': g, 'wall_s': round(time.time() - t)}
def watch():
    while not stop.is_set():
        x = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()
        for i, v in enumerate(x[:2]): mem[i] = max(mem[i], int(v))
        stop.wait(5)
stop = threading.Event(); w = threading.Thread(target=watch); w.start()
th = [threading.Thread(target=worker, args=(g,)) for g in range(torch.cuda.device_count())]
[t.start() for t in th]; [t.join() for t in th]; stop.set(); w.join()
bad = []
for u in UNITS:
    U = f"{OUT}/{u['unit']}"
    ok = os.path.exists(f'{U}/DONE') and os.path.exists(f'{U}/meta.json') and os.path.exists(f'{U}/scores.json.gz')
    if ok:
        m = json.load(open(f'{U}/meta.json')); ok = int(open(f'{U}/DONE').read()) == m['held_topics'] and (m['held_topics'] > 0 or os.path.exists(f'{U}/model/model.safetensors'))
    if not ok and u['unit'] not in skipped: bad.append(u['unit'])
meta |= {'queue_wall_s': round(time.time() - t1), 'total_wall_s': round(time.time() - T0), 'peak_gpu_mem_mib': mem, 'unit_timing': timing,
         'failed': fail, 'invalid': bad, 'skipped_for_budget': skipped, 'max_session_s': MAX_S}
json.dump(meta, open(f'{OUT}/session_meta_{int(T0)}.json', 'w'), indent=1); print(meta, flush=True)
assert not fail and not bad""")]
k = f"notebooks/kaggle/{SLUG}"; os.makedirs(k, exist_ok=True)
json.dump({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5},
          open(f"{k}/{SLUG}.ipynb", "w"), indent=1)
json.dump({"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
           "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/reteco-code", f"{OWNER}/{DS}"],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{k}/kernel-metadata.json", "w"), indent=1)
print("wrote", d, k, len(units), "units")
