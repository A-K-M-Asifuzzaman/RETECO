"""DG-1 diagnostics for any run (TRAIN split): ID-free near-miss intrusion NMI@10, pool recall PR@k, sibling confusion SC@10.

near-miss (proposal §6.3): non-gold d in the top-10 with max_g cos(e(d), e(g)) >= rho_dom(p), e = frozen encoder
embeddings from run_dense.py (shards aligned with corpus order). Encoder cosines are not comparable across models, so
rho is calibrated per domain as the p-th percentile of the NULL distribution max_g cos(e(random doc), e(g)) over the
domain's gold sets (p in {99, 99.9}); a near-miss is "closer to the evidence than 99% of random corpus documents".
"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco import data as D
from reteco.evaluation import read_run

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--variant", required=True)
ap.add_argument("--emb", required=True, help="<emb>/<model_tag>"); ap.add_argument("--split", default="train")
ap.add_argument("--pcts", default="99,99.9"); ap.add_argument("--domains", nargs="*")
a = ap.parse_args()
pcts = [float(r) for r in a.pcts.split(",")]
rng = np.random.default_rng(0)
track = "track1_tempo" if a.variant.startswith("1") else "track2_recor"
acc = {"n_fp": 0, "sib": 0, "pr100": [], **{f"nm@{r}": 0 for r in pcts}, "rho": {}}
for dom in sorted(os.listdir(f"{a.data}/{track}")):
    if a.domains and dom not in a.domains: continue
    shards = sorted(glob.glob(f"{a.emb}/{track}/{dom}/shard_*.npy"))
    rp = f"{a.runs}/{track}/{dom}/run_{a.variant}_{a.split}.trec"
    if not shards or not os.path.exists(rp): continue
    E = np.concatenate([np.load(s) for s in shards]).astype(np.float32)
    ids, _ = D.corpus(a.data, track, dom); pos = {d: i for i, d in enumerate(ids)}
    if track == "track1_tempo":
        topics = D.track1(a.data, dom, a.split, steps=a.variant.startswith("1b"))
    else:
        topics = D.track2(a.data, dom, a.split)
    sib = {}
    for t in topics:  # sibling-only gold within the same group (query / conversation)
        sib.setdefault(t.group, []).append(t)
    null = []
    rand = E[rng.integers(0, len(E), 2000)]
    for t in topics:
        G0 = E[[pos[g] for g in t.gold if g in pos]]
        null.append((rand[rng.integers(0, 2000, 200)] @ G0.T).max(1))
    null = np.concatenate(null)
    rho = {r: float(np.percentile(null, r)) for r in pcts}
    acc["rho"][dom] = {str(r): round(v, 4) for r, v in rho.items()}
    run = read_run(rp)
    for t in topics:
        ranked = sorted(run.get(t.tid, {}), key=run[t.tid].get, reverse=True) if t.tid in run else []
        acc["pr100"].append(len(set(ranked[:100]) & t.gold) / len(t.gold))
        fps = [d for d in ranked[:10] if d not in t.gold]
        if not fps: continue
        G = E[[pos[g] for g in t.gold if g in pos]]
        prox = (E[[pos[d] for d in fps]] @ G.T).max(1)
        sib_gold = set().union(*[s.gold for s in sib[t.group] if s.tid != t.tid]) - t.gold
        acc["n_fp"] += len(fps); acc["sib"] += sum(d in sib_gold for d in fps)
        for r in pcts: acc[f"nm@{r}"] += int((prox >= rho[r]).sum())
res = {"variant": a.variant, "split": a.split, "emb": a.emb, "n_topics": len(acc["pr100"]), "PR@100": round(float(np.mean(acc["pr100"])), 4),
       "SC@10": round(acc["sib"] / max(1, acc["n_fp"]), 4),
       **{f"NMI@10(p{r})": round(acc[f"nm@{r}"] / max(1, acc["n_fp"]), 4) for r in pcts}, "n_fp": acc["n_fp"], "rho_per_domain": acc["rho"]}
print(json.dumps(res))
