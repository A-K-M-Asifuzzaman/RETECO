"""Generate the DG-2 pilot kernel: {1b, 2a} x folds {0,1} x {zeroshot, std, typed}, MiniLM-L6, TRAIN folds only."""
import json, os
slug = "reteco-dg2-pilot"
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = [
md("# RETECO DG-2 pilot — typed vs standard negatives (TRAIN folds only; dev untouched)"),
code("""import os, sys, glob, json, subprocess, time, hashlib
T0 = time.time()
CODE = os.path.dirname(glob.glob('/kaggle/input/**/GIT_COMMIT', recursive=True)[0])
INP = os.path.dirname(glob.glob('/kaggle/input/**/train_v1.jsonl', recursive=True)[0])
DATA, WORK, REV = '/tmp/reteco_v1.1', '/kaggle/working', 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
print('code', open(f'{CODE}/GIT_COMMIT').read().strip(), 'inputs', INP, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{CODE}/requirements/kaggle.txt', 'huggingface_hub'], check=True)
from huggingface_hub import snapshot_download
snapshot_download('DataScience-UIBK/RETECO-SemEval2027', repo_type='dataset', revision=REV, local_dir=DATA)
bad = []
for ln in open(f'{CODE}/configs/manifest_v1.1.sha256'):
    h, p = ln.split(maxsplit=1); p = p.strip()[2:]
    d = hashlib.sha256()
    with open(f'{DATA}/{p}', 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): d.update(c)
    if d.hexdigest() != h: bad.append(p)
assert not bad, bad[:3]
import torch; print('gpus', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)"""),
code("""def run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if not line.startswith('Loading weights'): print(line, end='', flush=True)
    assert p.wait() == 0, cmd
for sub in ('1b', '2a'):
    for fold in (0, 1):
        for arm in ('zeroshot', 'std', 'typed'):
            if time.time() - T0 > 10.5 * 3600: print('deadline; stopping'); break
            run([sys.executable, '-u', f'{CODE}/scripts/train_reranker.py', '--data', DATA, '--negs', f'{INP}/train_v1.jsonl',
                 '--cands', f'{INP}/cands', '--sub', sub, '--arm', arm, '--fold', str(fold), '--device', 'cuda',
                 '--bs', '16', '--out', f'{WORK}/dg2_pilot'])
print('total hours', round((time.time() - T0) / 3600, 2))"""),
]
d = f"notebooks/kaggle/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
           "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"), indent=1)
json.dump({"id": f"asifzaman2743/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["asifzaman2743/reteco-code", "asifzaman2743/reteco-stage-c-inputs"],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
