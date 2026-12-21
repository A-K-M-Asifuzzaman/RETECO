"""Phase 1C: five-fold validation of bge-reranker-base (Arm A) fused with the frozen first stage, Track 2a TRAIN only.
Frozen in docs/phase1c/INDEPENDENT_VALIDATION.md before folds 1-4 were run. No dev, no tuning.
Systems, all on identical topics (each scored by models/weights that never saw its fold):
  A bm25_hist    official BM25 + conversation history (no training)
  B first_stage  frozen Phase 1A first stage, global weights, full depth, out of fold
  C domain_fusion Phase 1B domain-aware RRF, out of fold
  D rerank       bge-reranker-base Arm A reorders B's top 100; B's tail after
  E rerank+fs    equal-weight RRF (k=60) of D's list and B's list
Primary population: folds 1-4 (fold 0 suggested the fusion idea). Descriptive: all five folds.
usage: p1c_analyze.py --units DIR [DIR ...] [--folds 0,1,2,3,4] [--primary 1,2,3,4] [--out results/phase1c]"""
import argparse, glob, gzip, hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, f"{HERE}/../src")
import p1b_analyze as P
from reteco import data as Dm
from reteco.evaluation import read_run, write_run
from reteco.stats import holm, paired_test
ap = argparse.ArgumentParser(); ap.add_argument("--units", nargs="+", required=True); ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--primary", default="1,2,3,4"); ap.add_argument("--out", default="results/phase1c"); a = ap.parse_args()
FOLDS, PRIM = [int(x) for x in a.folds.split(",")], [int(x) for x in a.primary.split(",")]
TR, DOMS, cl = P.TR, P.DOMS, P.cl
folds = json.load(open("configs/folds_train_v1.json"))[TR]
fold_of, turn, reuse = {}, {}, {}
for d in DOMS:
    conv = {}
    for t in Dm.track2(P.R, d, "train"): conv.setdefault(t.group, []).append(t); fold_of[(d, t.tid)] = folds[d][t.group]
    for ts in conv.values():
        seen = set()
        for t in sorted(ts, key=lambda x: int(x.tid.rsplit("_turn_", 1)[1])):
            n = int(t.tid.rsplit("_turn_", 1)[1]); turn[(d, t.tid)] = str(n) if n < 5 else "5+"
            reuse[(d, t.tid)] = "first turn" if n == 1 else ("gold reused from earlier turns" if t.gold & seen else "only new gold")
            seen |= t.gold
keys = sorted(k for k in fold_of if fold_of[k] in FOLDS)

# --- systems -----------------------------------------------------------------------------------------------------
lists = {"bm25_hist": {}, "first_stage": {}, "domain_fusion": {}, "rerank": {}, "rerank+fs": {}}
for d in DOMS:
    for name, path in (("bm25_hist", f"results/phase1a/bm25/{TR}/{d}/run_2a_hist_train.trec"),
                       ("domain_fusion", f"results/phase1b/domain_fusion/{TR}/{d}/run_2a_domfuse_oof_train.trec")):
        r = read_run(path); lists[name] |= {(d, t): sorted(s, key=s.get, reverse=True) for t, s in r.items()}
    lists["first_stage"] |= {(d, t): l for t, l in P.fs[d].items()}
units, ckpt = {}, {}
for f in FOLDS:
    u = [p for dd in a.units for p in glob.glob(f"{dd}/base_A_f{f}") if os.path.exists(f"{p}/DONE")]
    assert len(u) == 1, f"need exactly one finished base_A_f{f}, found {u}"
    units[f] = u[0]; rr, fu = P.unit_lists(u[0])
    assert {k for k in rr} == {k for k in keys if fold_of[k] == f}, f"fold {f}: reranked topics != held-out topics"
    lists["rerank"] |= rr; lists["rerank+fs"] |= fu
    m = json.load(open(f"{u[0]}/meta.json")); mp = f"{u[0]}/model/model.safetensors"
    ckpt[f"base_A_f{f}"] = {"meta": m, "checkpoint": {"path": mp, "bytes": os.path.getsize(mp),
                            "sha256": hashlib.sha256(open(mp, "rb").read()).hexdigest()} if os.path.exists(mp) else None}
lists = {n: {k: l[k] for k in keys} for n, l in lists.items()}
S = {n: P.score_lists(l) for n, l in lists.items()}
assert all(set(v) == set(keys) for v in S.values()), "every system must score exactly the same topics"
os.makedirs(a.out, exist_ok=True)
for n, l in lists.items():                                    # predictions (ignored by git, reproducible from the scores)
    for d in DOMS:
        r = {t: x for (dd, t), x in l.items() if dd == d}
        if r:
            os.makedirs(f"{a.out}/runs/{n}/{TR}/{d}", exist_ok=True); write_run(f"{a.out}/runs/{n}/{TR}/{d}/run_2a_{n.replace('+', '_')}_oof_train.trec", r, n)

# --- analysis ----------------------------------------------------------------------------------------------------
M = ("nDCG@10", "MRR", "R@10", "R@100")
nd = lambda s, ks: {k: s[k]["nDCG@10"] for k in ks}
def macro(s, ks, m):
    by = {}
    for k in ks: by.setdefault(k[0], []).append(s[k][m])
    return float(np.mean([np.mean(v) for v in by.values()]))
SEC = {"E-B": ("rerank+fs", "first_stage"), "E-A": ("rerank+fs", "bm25_hist"), "D-B": ("rerank", "first_stage"),
       "D-C": ("rerank", "domain_fusion"), "C-B": ("domain_fusion", "first_stage")}


def analyse(ks, n_boot=10000):
    out = {"topics": len(ks), "conversations": len({(k[0], cl(*k)) for k in ks}),
           "metrics": {n: {m: round(macro(s, ks, m), 5) for m in M} for n, s in S.items()}}
    t = {"E-C": paired_test(nd(S["rerank+fs"], ks), nd(S["domain_fusion"], ks), cl, n=n_boot)}
    for name, (x, y) in SEC.items(): t[name] = paired_test(nd(S[x], ks), nd(S[y], ks), cl, n=n_boot)
    for name, h in holm({n: t[n]["p_randomization"] for n in SEC}).items(): t[name]["holm_reject"] = h
    for name, v in t.items():
        x, y = (("rerank+fs", "domain_fusion") if name == "E-C" else SEC[name])
        v["relative"] = round(v["delta"] / out["metrics"][y]["nDCG@10"], 4)
        v["delta_other_metrics"] = {m: round(out["metrics"][x][m] - out["metrics"][y][m], 5) for m in M[1:]}
    out["tests"] = t
    out["per_domain_nDCG@10"] = {d: {"topics": sum(k[0] == d for k in ks), **{n: round(float(np.mean([s[k]["nDCG@10"] for k in ks if k[0] == d])), 4) for n, s in S.items()}}
                                 for d in DOMS if any(k[0] == d for k in ks)}
    for lab_name, lab in (("by_turn", turn), ("by_evidence", reuse)):
        g = {}
        for v in sorted({lab[k] for k in ks}):
            sk = [k for k in ks if lab[k] == v]
            g[v] = {"topics": len(sk), **{n: round(macro(s, sk, "nDCG@10"), 4) for n, s in S.items()}}
            for name, (x, y) in (("E-C", ("rerank+fs", "domain_fusion")), ("E-B", ("rerank+fs", "first_stage")), ("D-B", ("rerank", "first_stage"))):
                r = paired_test(nd(S[x], sk), nd(S[y], sk), cl, n=2000)
                g[v][f"{name}_delta"] = round(r["delta"], 4); g[v][f"{name}_ci95"] = [round(z, 4) for z in r["ci95"]]
        out[lab_name] = g
    return out


prim = [k for k in keys if fold_of[k] in PRIM]
res = {"units": {f: u for f, u in units.items()}, "folds": FOLDS, "primary_folds": PRIM,
       "primary_confirmatory": analyse(prim), "descriptive_all_folds": analyse(keys),
       "per_fold_descriptive": {f: {n: round(macro(s, [k for k in keys if fold_of[k] == f], "nDCG@10"), 5) for n, s in S.items()} for f in FOLDS}}
e = res["primary_confirmatory"]["tests"]["E-C"]; lo, hi = e["ci95"]
res["gate"] = "PASS" if lo > 0 else "INCONCLUSIVE" if e["delta"] > 0 else "FAIL"
json.dump(res, open(f"{a.out}/fusion_validation.json", "w"), indent=1)
json.dump(ckpt, open(f"{a.out}/checkpoints.json", "w"), indent=1)
with gzip.open(f"{a.out}/per_topic.json.gz", "wt") as f:
    json.dump({n: {f"{k[0]}|{k[1]}": v for k, v in s.items()} for n, s in S.items()}, f)
for pop in ("primary_confirmatory", "descriptive_all_folds"):
    r = res[pop]; print(pop, r["topics"], "topics", r["conversations"], "conversations"); print(json.dumps(r["metrics"]))
    print({k: (round(v["delta"], 4), [round(x, 4) for x in v["ci95"]], round(v["p_randomization"], 4), v.get("holm_reject")) for k, v in r["tests"].items()})
print("per fold", res["per_fold_descriptive"]); print("GATE:", res["gate"])
