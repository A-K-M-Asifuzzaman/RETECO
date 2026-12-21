"""Reciprocal Rank Fusion of several run directories/variants into one run (a-priori k=60; no tuning).
usage: fuse_runs.py --out DIR --name VIEW --inputs DIR:VARIANT [DIR:VARIANT ...] [--depth 1000] [--k 60]
Output: <out>/<track>/<dom>/run_<name>_<split>.trec for every domain where all inputs exist."""
import argparse, collections, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.evaluation import read_run, write_run

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--name", required=True); ap.add_argument("--inputs", nargs="+", required=True)
ap.add_argument("--depth", type=int, default=1000); ap.add_argument("--k", type=int, default=60)
a = ap.parse_args()
ins = [s.split(":") for s in a.inputs]
track = "track1_tempo" if ins[0][1].startswith("1") else "track2_recor"
base = ins[0][0]
for dom in sorted(os.listdir(f"{base}/{track}")):
    for split in ("train", "dev"):
        paths = [f"{d}/{track}/{dom}/run_{v}_{split}.trec" for d, v in ins]
        if not all(os.path.exists(p) for p in paths):
            continue
        fused = collections.defaultdict(lambda: collections.defaultdict(float))
        for p in paths:
            for q, docs in read_run(p).items():
                for r, d in enumerate(sorted(docs, key=docs.get, reverse=True)[: a.depth]):
                    fused[q][d] += 1.0 / (a.k + r + 1)
        os.makedirs(f"{a.out}/{track}/{dom}", exist_ok=True)
        write_run(f"{a.out}/{track}/{dom}/run_{a.name}_{split}.trec",
                  {q: sorted(s, key=s.get, reverse=True) for q, s in fused.items()}, f"rrf_{a.name}", a.depth)
