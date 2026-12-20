"""Build the Phase 1A reranking kernel + its private input dataset from frozen first-stage candidates.
usage: make_rerank_kernel.py CANDS_DIR sub:cand_view:mode [...]      e.g. results/phase1a/first_stage 1a:1a_fs:query
Both T4s are used (one process per GPU, domains split by topic count). Dev is scored blind: the kernel prints no metric."""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.evaluation import read_run, write_run
cands, specs, K = sys.argv[1], [s.split(":") for s in sys.argv[2:]], 100
OWNER, SLUG = "asifzaman2743", "reteco-p1a-rerank"
MODEL, REV = "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
d = "dist/reteco-p1a-cands"; shutil.rmtree(d, ignore_errors=True); n = {}
for sub, view, _ in specs:
    tr = "track1_tempo" if sub[0] == "1" else "track2_recor"
    for dom in sorted(os.listdir(f"{cands}/{tr}")):
        os.makedirs(f"{d}/cands/{tr}/{dom}", exist_ok=True)
        for sp in ("train", "dev"):
            r = read_run(f"{cands}/{tr}/{dom}/run_{view}_{sp}.trec"); n[(tr, dom)] = n.get((tr, dom), 0) + len(r)
            write_run(f"{d}/cands/{tr}/{dom}/run_{view}_{sp}.trec", {t: sorted(s, key=s.get, reverse=True) for t, s in r.items()}, "fs", K)
split = [[], []]; load = [0, 0]
for (tr, dom), c in sorted(n.items(), key=lambda x: -x[1]):                  # greedy balance over the two GPUs
    g = load.index(min(load)); split[g].append([tr, dom]); load[g] += c
json.dump({"title": "reteco-p1a-cands", "id": f"{OWNER}/reteco-p1a-cands", "licenses": [{"name": "other"}]}, open(f"{d}/dataset-metadata.json", "w"))
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = [code(f"""import glob, hashlib, json, os, platform, subprocess, sys, time
T0 = time.time()
CODE = os.path.dirname(glob.glob('/kaggle/input/**/GIT_COMMIT', recursive=True)[0])
CANDS = os.path.dirname(glob.glob('/kaggle/input/**/track1_tempo', recursive=True)[0])   # Kaggle flattens cands/
DATA, WORK = '/tmp/reteco_v1.1', '/kaggle/working/rerank'
REV = 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
SPECS, SPLIT = {[list(s) for s in specs]!r}, {split!r}
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{{CODE}}/requirements/kaggle.txt', 'huggingface_hub'], check=True)
from huggingface_hub import snapshot_download
snapshot_download('DataScience-UIBK/RETECO-SemEval2027', repo_type='dataset', revision=REV, local_dir=DATA)
for ln in open(f'{{CODE}}/configs/manifest_v1.1.sha256'):
    h, p = ln.split(maxsplit=1)
    assert hashlib.sha256(open(f'{{DATA}}/{{p.strip()[2:]}}', 'rb').read()).hexdigest() == h, p
print('dataset verified', flush=True)
snapshot_download('{MODEL}', revision='{REV}')
import torch, sentence_transformers, transformers
meta = {{'model': '{MODEL}', 'model_revision': '{REV}', 'code_commit': open(f'{{CODE}}/GIT_COMMIT').read().strip(), 'data_revision': REV,
        'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'sentence_transformers': sentence_transformers.__version__, 'k': {K}, 'max_len': 512, 'precision': 'fp16', 'specs': SPECS,
        'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'setup_s': round(time.time() - T0)}}
print(meta, flush=True)"""),
code(f"""t1 = time.time()
def cmds(gpu):
    out = []
    for sub, view, mode in SPECS:
        tr = 'track1_tempo' if sub[0] == '1' else 'track2_recor'
        doms = [d for t, d in SPLIT[gpu] if t == tr]
        if doms: out.append([sys.executable, '-u', f'{{CODE}}/scripts/run_rerank.py', '--data', DATA, '--cands', CANDS, '--cand_view', view,
            '--view', f'{{sub}}_rr', '--mode', mode, '--model', '{MODEL}', '--revision', '{REV}', '--out', WORK, '--k', '{K}', '--bs', '64', '--domains', *doms])
    return out
import threading
mem, fail = [0, 0], []
def worker(g):
    for c in cmds(g):
        p = subprocess.Popen(c, env={{**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for l in p.stdout:
            if 'topics' in l or 'Error' in l or 'error' in l: print(f'[gpu{{g}}]', l, end='', flush=True)
        if p.wait(): fail.append(c)
def watch():
    while not stop.is_set():
        u = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()
        for i, x in enumerate(u[:2]): mem[i] = max(mem[i], int(x))
        stop.wait(5)
stop = threading.Event(); w = threading.Thread(target=watch); w.start()
th = [threading.Thread(target=worker, args=(g,)) for g in range(torch.cuda.device_count())]
assert len(th) == 2, 'kernel expects 2 GPUs'
[t.start() for t in th]; [t.join() for t in th]; stop.set(); w.join()
meta |= {{'rerank_wall_s': round(time.time() - t1), 'total_wall_s': round(time.time() - T0), 'peak_gpu_mem_mib': mem, 'failed': fail}}
json.dump(meta, open('/kaggle/working/run_meta.json', 'w'), indent=1); print(meta, flush=True)
assert not fail""")]
k = f"notebooks/kaggle/{SLUG}"; os.makedirs(k, exist_ok=True)
json.dump({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5},
          open(f"{k}/{SLUG}.ipynb", "w"), indent=1)
json.dump({"id": f"{OWNER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
           "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{OWNER}/reteco-code", f"{OWNER}/reteco-p1a-cands"],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{k}/kernel-metadata.json", "w"), indent=1)
print("wrote", d, k, "topics per GPU", load)
