"""Weighted RRF of several runs; weights chosen by grouped CV on TRAIN, then frozen and applied to any split.
  fit  : fuse_cv.py fit --sub 1a --inputs DIR:VIEW ... --out results/x --name 1a_fs     -> <out>/<name>.json + train run (full-train weights)
  apply: fuse_cv.py apply --config results/x/1a_fs.json --split dev                      (no labels are read)
The reported `oof` score uses, for each fold, weights picked on the other four folds. Objective: domain-macro nDCG@10 (official)."""
import argparse, itertools, json, os, sys
from math import log2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from reteco import data as D
from reteco.evaluation import read_qrels, read_run, write_run
DATA, K0 = "data/reteco_v1.1", 60
GRID = (0.0, 0.25, 0.5, 1.0)
track_of = lambda sub: "track1_tempo" if sub[0] == "1" else "track2_recor"


def load(inputs, track, split, depth):
    """{(dom, tid): [ranked ids per input]}"""
    out = {}
    for dom in sorted(os.listdir(f"{DATA}/{track}")):
        runs = [read_run(f"{d}/{track}/{dom}/run_{v}_{split}.trec") for d, v in inputs]
        for t in set().union(*runs):
            out[(dom, t)] = [sorted(r.get(t, {}), key=r[t].get, reverse=True)[:depth] if t in r else [] for r in runs]
    return out


def fuse(lists, w, depth=1000):
    s = {}
    for l, x in zip(lists, w):
        if x:
            for r, d in enumerate(l):
                s[d] = s.get(d, 0.0) + x / (K0 + r + 1)
    return sorted(s, key=s.get, reverse=True)[:depth]


def ndcg(top, gold):
    return sum(1 / log2(i + 2) for i, d in enumerate(top[:10]) if d in gold) / sum(1 / log2(i + 2) for i in range(min(10, len(gold))))


def macro(keys, val):
    by = {}
    for (d, t) in keys: by.setdefault(d, []).append(val[(d, t)])
    return float(np.mean([np.mean(v) for v in by.values()]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["fit", "apply"]); ap.add_argument("--sub"); ap.add_argument("--inputs", nargs="+")
    ap.add_argument("--out"); ap.add_argument("--name"); ap.add_argument("--config"); ap.add_argument("--split", default="train")
    a = ap.parse_args()
    if a.cmd == "apply":
        c = json.load(open(a.config)); tr = track_of(c["sub"]); w = c["weights"]; out, name = os.path.dirname(a.config), c["name"]
        L = load([i.split(":") for i in c["inputs"]], tr, a.split, 1000)
    else:
        tr = track_of(a.sub); inputs = [i.split(":") for i in a.inputs]; out, name = a.out, a.name
        folds = json.load(open("configs/folds_train_v1.json"))[tr]; L = load(inputs, tr, "train", 1000); gold, fold = {}, {}
        for dom in sorted(os.listdir(f"{DATA}/{tr}")):
            q = read_qrels(f"{DATA}/{tr}/{dom}/{'qrels_steps' if a.sub == '1b' else 'qrels'}_train.txt")
            ts = D.track1(DATA, dom, "train", steps=a.sub == "1b") if a.sub[0] == "1" else D.track2(DATA, dom, "train")
            for t in ts:
                gold[(dom, t.tid)] = {d for d, r in q[t.tid].items() if r > 0}; fold[(dom, t.tid)] = folds[dom][t.group]
        # max weight fixed to 1 (only ratios matter); candidates from the top-100 of each input suffice for a top-10 objective
        ws = [w for w in itertools.product(GRID, repeat=len(inputs)) if max(w) == 1.0]; S = {k: [x[:100] for x in l] for k, l in L.items()}
        val = {w: {k: ndcg(fuse(S.get(k, [[]] * len(inputs)), w, 10), gold[k]) for k in gold} for w in ws}
        oof, picks = {}, []
        for f in range(5):
            tune = [k for k in gold if fold[k] != f]; best = max(ws, key=lambda w: macro(tune, val[w])); picks.append(best)
            oof |= {k: val[best][k] for k in gold if fold[k] == f}
        w = max(ws, key=lambda w: macro(gold, val[w])); eye = [tuple(float(i == j) for j in range(len(inputs))) for i in range(len(inputs))]
        res = {"sub": a.sub, "name": name, "inputs": a.inputs, "weights": w, "oof_nDCG@10": round(macro(gold, oof), 5), "fold_picks": picks,
               "singles_nDCG@10": {i: round(macro(gold, val[e]), 5) for i, e in zip(a.inputs, eye)}, "equal_weights_nDCG@10": round(macro(gold, val[(1.0,) * len(inputs)]), 5),
               "R@100": round(macro(gold, {k: len(set(fuse(L.get(k, [[]] * len(inputs)), w, 100)) & gold[k]) / len(gold[k]) for k in gold}), 5)}
        os.makedirs(out, exist_ok=True); json.dump(res | {"oof_per_topic": {f"{d}|{t}": round(v, 5) for (d, t), v in oof.items()}}, open(f"{out}/{name}.json", "w"))
        print(json.dumps(res))
    by = {}
    for (d, t), l in L.items(): by.setdefault(d, {})[t] = fuse(l, w)
    for d, r in by.items():
        os.makedirs(f"{out}/{tr}/{d}", exist_ok=True); write_run(f"{out}/{tr}/{d}/run_{name}_{a.split}.trec", r, name)
