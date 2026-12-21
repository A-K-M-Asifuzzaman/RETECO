"""Generate a Stage B Kaggle kernel for ONE embedding model (one model per kernel keeps each run < 12 h).
usage: make_stage_b_kernel.py MODEL BATCH_SIZE SLUG [--resume-from OWNER/KERNEL]"""
import json, os, sys
model, bs, slug = sys.argv[1], int(sys.argv[2]), sys.argv[3]
resume = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--resume-from" else None
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = [
md(f"# RETECO Stage B — dense retrieval with `{model}` (GPU T4, internet on)\n"
   "Pinned HF revision + SHA-256 manifest check; live progress; stops cleanly before Kaggle's 12 h limit so outputs are "
   "saved and a follow-up version can resume."),
code(f"""import os, sys, json, subprocess, time, platform, random, glob, hashlib
T_START = time.time(); DEADLINE = T_START + 10.5 * 3600
CODE = os.path.dirname(glob.glob('/kaggle/input/**/GIT_COMMIT', recursive=True)[0])
DATA, WORK = '/tmp/reteco_v1.1', '/kaggle/working'
REV = 'c21e10ba8aa60eaa201f60fc4604364469c5ec17'
MODEL, BS, SEED = {model!r}, {bs}, 20270101
TAG = MODEL.split('/')[-1]
print('code', open(f'{{CODE}}/GIT_COMMIT').read().strip(), flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{{CODE}}/requirements/kaggle.txt', 'huggingface_hub'], check=True)
def run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end='', flush=True)
    assert p.wait() == 0, f'failed: {{cmd}}'"""),
code("""from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download('DataScience-UIBK/RETECO-SemEval2027', repo_type='dataset', revision=REV, local_dir=DATA)
bad = []
for ln in open(f'{CODE}/configs/manifest_v1.1.sha256'):
    h, p = ln.split(maxsplit=1); p = p.strip()[2:]
    d = hashlib.sha256()
    with open(f'{DATA}/{p}', 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): d.update(chunk)
    if d.hexdigest() != h: bad.append(p)
assert not bad, f'dataset mismatch: {bad[:5]}'
print(f'dataset verified in {time.time()-t0:.0f}s', flush=True)"""),
code("""import numpy as np, torch, psutil, sentence_transformers, transformers
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
meta = {'model': MODEL, 'batch_size': BS, 'code_commit': open(f'{CODE}/GIT_COMMIT').read().strip(), 'data_revision': REV,
        'seed': SEED, 'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'transformers': transformers.__version__, 'sentence_transformers': sentence_transformers.__version__,
        'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        'ram_gb': round(psutil.virtual_memory().total / 2**30, 1)}
print(meta, flush=True)
found = glob.glob('/kaggle/input/**/runs', recursive=True) + glob.glob('/kaggle/input/**/emb', recursive=True)
for prev in found:
    subprocess.run(['cp', '-rn', prev, WORK]); print('resumed', prev, flush=True)
EXPECT_RESUME = {bool(resume)!r}
assert found or not EXPECT_RESUME, 'resume source attached in metadata but not found under /kaggle/input: stop before wasting GPU hours'
print('done markers present:', len(glob.glob(f'{{WORK}}/runs/{{TAG}}/*/*/DONE')), flush=True)"""),
code("""t0 = time.time()
run([sys.executable, '-u', f'{CODE}/scripts/run_dense.py', '--data', DATA, '--model', MODEL, '--out', f'{WORK}/runs/{TAG}',
     '--emb', f'{WORK}/emb', '--device', 'cuda', '--bs', str(BS), '--deadline', str(DEADLINE)])
meta['wall_s'] = round(time.time() - t0)
meta['complete'] = len(glob.glob(f'{WORK}/runs/{TAG}/*/*/DONE')) == 24
json.dump(meta, open(f'{WORK}/run_meta_{TAG}.json', 'w'), indent=1); print(meta, flush=True)"""),
code("""if meta['complete']:
    for split in ('train', 'dev'):
        run([sys.executable, '-u', f'{CODE}/scripts/evaluate_runs.py', '--data', DATA, '--runs', f'{WORK}/runs/{TAG}',
             '--split', split, '--out', f'{WORK}/runs/{TAG}/eval_{split}.json'])
print('total hours', round((time.time() - T_START) / 3600, 2))"""),
]
d = f"notebooks/kaggle/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
           "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"), indent=1)
json.dump({"id": f"asifzaman2743/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["asifzaman2743/reteco-code"],
           "competition_sources": [], "kernel_sources": [resume] if resume else [], "model_sources": []},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
