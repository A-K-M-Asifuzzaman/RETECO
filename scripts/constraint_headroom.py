"""Upper bound on what eliminating each TRACE violation type could buy (TRAIN; label-based oracle, not a system).
For a run's top-100, delete every NON-GOLD document of a type and re-score nDCG@10. Control: delete equally many random
non-gold documents with the same rank profile (bins 1-10, 11-30, 31-100; mean of 10 draws), so rank alone gives no excess. excess = typed gain - control gain: value specific to the type.
 NM   max cos to gold >= domain p99 null (proposal 6.3) | TEMP explicit years disjoint from the need's years (Track 1)
 TEMP_rule same test but label-free, so it also deletes gold: a deployable hard filter | SIB gold of a sibling requirement only
 CTX  in the top-50 of the turn-only (unresolved) view (Track 2)
usage: constraint_headroom.py RUN_DIR sub:view"""
import collections, glob, json, os, sys
import numpy as np
sys.path[:0] = ["src", "scripts"]
from fuse_cv import ndcg
from reteco import data as D
from reteco.evaluation import read_qrels, read_run
from reteco.negatives import calibrate_rho
from reteco.temporal import disjoint, intervals
R = "data/reteco_v1.1"; sub, view = sys.argv[2].split(":"); tr = "track1_tempo" if sub[0] == "1" else "track2_recor"
rng = np.random.default_rng(20270101); rows = []; cnt = collections.Counter()
for dom in sorted(os.listdir(f"{R}/{tr}")):
    ids, tx = D.corpus(R, tr, dom); pos = {d: i for i, d in enumerate(ids)}
    E = np.concatenate([np.load(p) for p in sorted(glob.glob(f"embeddings/bge-base-en-v1.5/{tr}/{dom}/shard_*.npy"))]).astype("f4")
    ts = D.track1(R, dom, "train", sub == "1b") if sub[0] == "1" else D.track2(R, dom, "train")
    q = read_qrels(f"{R}/{tr}/{dom}/{'qrels_steps' if sub == '1b' else 'qrels'}_train.txt"); run = read_run(f"{sys.argv[1]}/{tr}/{dom}/run_{view}_train.trec")
    ctx = read_run(f"results/hybrid/{tr}/{dom}/run_2a_hyb_train.trec") if sub == "2a" else {}
    gold = {t.tid: {d for d, x in q[t.tid].items() if x > 0} for t in ts}; rho = calibrate_rho(E, [[pos[g] for g in gold[t.tid] if g in pos] for t in ts])
    grp = collections.defaultdict(list); [grp[t.group].append(t.tid) for t in ts]
    for t in ts:
        g, r = gold[t.tid], run.get(t.tid, {}); top = sorted(r, key=r.get, reverse=True)[:100]; fp = [d for d in top if d not in g]
        prox = (E[[pos[d] for d in fp]] @ E[[pos[x] for x in g if x in pos]].T).max(1); ty = {"NM": {d for d, p in zip(fp, prox) if p >= rho}}
        if sub[0] == "1":
            qi = intervals(" ".join([t.query, t.step or ""] + t.time)); bad = {d for d in top if disjoint(qi, intervals(tx[pos[d]]))}
            ty["TEMP"] = bad - g; ty["TEMP_rule"] = bad; cnt["topics_with_explicit_years"] += bool(qi); cnt["gold_in_top100"] += len(g & set(top)); cnt["gold_hit_by_TEMP_rule"] += len(bad & g)
        if sub != "1a": ty["SIB"] = set().union(*[gold[s] for s in grp[t.group]]) - g
        if sub == "2a": c = ctx.get(t.tid, {}); ty["CTX"] = set(sorted(c, key=c.get, reverse=True)[:50]) - g
        base = ndcg(top, g); m = {"base": base}
        for k, s in ty.items():
            s = s & set(top); n = len(s - g); cnt[f"{k}_in_fp@10"] += len((s - g) & set(top[:10])); m[k] = ndcg([d for d in top if d not in s], g) - base
            ctl = []
            for _ in range(10):
                x = set()
                for lo, hi in ((0, 10), (10, 30), (30, 100)):
                    b = [d for d in top[lo:hi] if d not in g]; kbin = sum(d in s for d in b)
                    if kbin: x |= {b[i] for i in rng.choice(len(b), kbin, replace=False)}
                assert len(x) == n; ctl.append(ndcg([d for d in top if d not in x], g) - base)
            m[k + "_control"] = float(np.mean(ctl))
        cnt["fp@10"] += len(set(top[:10]) - g); rows.append((dom, t.group, m))
by = collections.defaultdict(lambda: collections.defaultdict(list)); [by[d][c].append(m) for d, c, m in rows]
keys = [k for k in rows[0][2] if k != "base" and not k.endswith("_control")]
def mac(f, sample=False):
    v = []
    for cl in by.values():
        c = list(cl.values()); c = [c[i] for i in rng.integers(0, len(c), len(c))] if sample else c; v.append(np.mean([f(m) for x in c for m in x]))
    return float(np.mean(v))
res = {"sub": sub, "view": view, "base_nDCG@10": round(mac(lambda m: m["base"]), 4), "n": len(rows), "counts": dict(cnt), "types": {}}
for k in keys:
    ex = lambda m: m[k] - m[k + "_control"]; b = [mac(ex, True) for _ in range(2000)]
    res["types"][k] = {"oracle_gain": round(mac(lambda m: m[k]), 4), "random_control_gain": round(mac(lambda m: m[k + "_control"]), 4), "excess": round(mac(ex), 4),
                       "excess_ci95": [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])], "share_of_fp@10": round(cnt[f"{k}_in_fp@10"] / cnt["fp@10"], 4)}
print(json.dumps(res, indent=1))
