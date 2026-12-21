"""Build the Phase 1D dev-scoring Kaggle job: frozen first-stage dev candidates (private dataset) + the final model from the
training notebook's output (kernel source). The job verifies data, model SHA-256 and code commit, scores on both T4s
(domains split by topic count) and prints no metric: dev is evaluated once, locally, by scripts/p1d_dev_eval.py.
usage: make_score_kernel.py MODEL_SHA256"""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.evaluation import read_run, write_run
OWNER, SLUG, DS, TRAIN_KERNEL, K = "asifzaman2743", "reteco-p1d-dev", "reteco-p1d-devcands", "reteco-p1d-train", 100
SHA = sys.argv[1]; TR = "track2_recor"
d = f"dist/{DS}"; shutil.rmtree(d, ignore_errors=True); n = {}
for dom in sorted(os.listdir(f"results/phase1a/first_stage/{TR}")):
    r = read_run(f"results/phase1a/first_stage/{TR}/{dom}/run_2a_fs_dev.trec"); n[dom] = len(r); os.makedirs(f"{d}/{TR}/{dom}")
    write_run(f"{d}/{TR}/{dom}/run_2a_fs_dev.trec", {t: sorted(s, key=s.get, reverse=True) for t, s in r.items()}, "2a_fs", 1000)
split, load = [[], []], [0, 0]
for dom, c in sorted(n.items(), key=lambda x: -x[1]):
    g = load.index(min(load)); split[g].append(dom); load[g] += c
json.dump({"title": DS, "id": f"{OWNER}/{DS}", "licenses": [{"name": "other"}]}, open(f"{d}/dataset-metadata.json", "w"))
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = [code("""import glob, hashlib, json, os, subprocess, sys, threading, time
T0 = time.time()
CODE = os.path.dirname(glob.glob('/kaggle/input/**/GIT_COMMIT', recursive=True)[0])
CANDS = os.path.dirname(os.path.dirname(glob.glob('/kaggle/input/**/run_2a_fs_dev.trec', recursive=True)[0]))
MODEL = os.path.dirname(glob.glob('/kaggle/input/**/final_A_all/model/model.safetensors', recursive=True)[0])
DATA, OUT, REV = '/tmp/reteco_v1.1', '/kaggle/working/p1d_dev', 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
assert hashlib.sha256(open(f'{MODEL}/model.safetensors', 'rb').read()).hexdigest() == '""" + SHA + """', 'model is not the frozen checkpoint'
os.makedirs('/tmp/cands', exist_ok=True)
if not os.path.exists('/tmp/cands/track2_recor'): os.symlink(CANDS, '/tmp/cands/track2_recor')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements/kaggle_p1b.txt'], check=True)
from huggingface_hub import snapshot_download
snapshot_download('DataScience-UIBK/RETECO-SemEval2027', repo_type='dataset', revision=REV, local_dir=DATA)
for ln in open(f'{CODE}/configs/manifest_v1.1.sha256'):
    h, p = ln.split(maxsplit=1)
    assert hashlib.sha256(open(f'{DATA}/{p.strip()[2:]}', 'rb').read()).hexdigest() == h, p
print('dataset, model and candidates verified; code', open(f'{CODE}/GIT_COMMIT').read().strip(), flush=True)
SPLIT = """ + repr(split) + """
fail, mem = [], [0, 0]
def worker(g):
    c = [sys.executable, '-u', f'{CODE}/scripts/score_reranker.py', '--data', DATA, '--split', 'dev', '--cands', '/tmp/cands', '--model_dir', MODEL,
         '--out', OUT, '--domains', *SPLIT[g]]
    p = subprocess.run(c, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}, capture_output=True, text=True)
    print(f'[gpu{g}]', p.stdout[-3000:], p.stderr[-2000:] if p.returncode else '', flush=True)
    if p.returncode: fail.append(g)
def watch():
    while not stop.is_set():
        x = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()
        for i, v in enumerate(x[:2]): mem[i] = max(mem[i], int(v))
        stop.wait(5)
t1 = time.time(); stop = threading.Event(); w = threading.Thread(target=watch); w.start()
th = [threading.Thread(target=worker, args=(g,)) for g in range(2)]; [t.start() for t in th]; [t.join() for t in th]; stop.set(); w.join()
meta = {'code_commit': open(f'{CODE}/GIT_COMMIT').read().strip(), 'model_sha256': '""" + SHA + """', 'split': SPLIT, 'score_wall_s': round(time.time() - t1),
        'total_wall_s': round(time.time() - T0), 'peak_gpu_mem_mib': mem, 'failed': fail}
json.dump(meta, open(f'{OUT}/session_meta.json', 'w'), indent=1); print(meta, flush=True)
assert not fail""")]
k = f"notebooks/kaggle/{SLUG}"; os.makedirs(k, exist_ok=True)
json.dump({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5},
          open(f"{k}/{SLUG}.ipynb", "w"), indent=1)
json.dump({"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
           "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/reteco-code", f"{OWNER}/{DS}"],
           "competition_sources": [], "kernel_sources": [f"{OWNER}/{TRAIN_KERNEL}"], "model_sources": []}, open(f"{k}/kernel-metadata.json", "w"), indent=1)
print("wrote", d, k, "topics per GPU", load)
