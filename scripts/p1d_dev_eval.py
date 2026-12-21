"""Phase 1D: the single frozen dev evaluation of Track 2a (the SECOND look at dev; Phase 1A was the first).
Refuses to run twice (results/phase1d/dev_eval.json). Systems, all on identical dev topics, qrels, corpus and rules:
  A  official BM25 + conversation history   (starter-kit baseline reproduced exactly in Phase 1A: results/phase1a/bm25_repro)
  B  frozen Phase 1A global first stage     (results/phase1a/first_stage, run_2a_fs_dev)
  E  B + final trained bge-reranker-base, equal-weight RRF k=60   (Kaggle reteco-p1d-dev output)
  D  the reranker alone (E's component; descriptive, no test)
Official numbers come from the organizers' score_runs.py; per-topic pytrec_eval scores (same rules) drive the paired
tests. Primary E - A, secondary E - B. Clusters = conversations, strata = domains, 10,000 resamples.
usage: p1d_dev_eval.py KAGGLE_OUT_DIR"""
import glob, json, os, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, "src")
from reteco import data as D
from reteco.evaluation import per_topic, read_qrels, read_run
from reteco.stats import paired_test
R, TR, OUT = "data/reteco_v1.1", "track2_recor", "results/phase1d"
if os.path.exists(f"{OUT}/dev_eval.json"):
    sys.exit("dev was already evaluated in Phase 1D; no second evaluation")
K = sys.argv[1]; DOMS = sorted(os.listdir(f"{R}/{TR}"))
src = {"A": lambda d: f"results/phase1a/bm25_repro/{TR}/{d}/run_2a_hist_dev.trec", "B": lambda d: f"results/phase1a/first_stage/{TR}/{d}/run_2a_fs_dev.trec",
       "D": lambda d: f"{K}/rerank/{TR}/{d}/run_2a_dev.trec", "E": lambda d: f"{K}/E/{TR}/{d}/run_2a_dev.trec"}
official, S = {}, {}
for name, f in src.items():                                         # official layout + official scorer
    root = f"{OUT}/dev_runs/{name}"
    for d in DOMS:
        os.makedirs(f"{root}/{TR}/{d}", exist_ok=True); shutil.copy(f(d), f"{root}/{TR}/{d}/run_2a_dev.trec")
    p = subprocess.run([sys.executable, "external/RETECO/starter_kit/score_runs.py", "--data", R, "--runs", root, "--subtrack", "2a", "--split", "dev"],
                       capture_output=True, text=True, check=True)
    official[name] = json.loads(p.stdout)
    S[name] = {(d, t): m for d in DOMS for t, m in per_topic(read_qrels(f"{R}/{TR}/{d}/qrels_dev.txt"), read_run(f(d))).items()}
keys = sorted(S["A"]); assert all(sorted(v) == keys for v in S.values()), "systems must be scored on identical topics"
macro = lambda s, ks, m: float(np.mean([np.mean([s[k][m] for k in ks if k[0] == d]) for d in DOMS if any(k[0] == d for k in ks)]))
cl = lambda d, t: t.rsplit("_turn_", 1)[0]
M = ("nDCG@10", "MRR", "R@10", "R@100")
res = {"note": "SECOND documented dev evaluation (Phase 1A was the first); dev is not an untouched holdout; not a hidden-test score",
       "topics": len(keys), "conversations": len({(d, cl(d, t)) for d, t in keys}),
       "official_scorer": {n: o for n, o in official.items()},
       "metrics": {n: {m: round(macro(s, keys, m), 5) for m in M} for n, s in S.items()}}
for n in S:                                                         # our per-topic aggregation must equal the official scorer
    off = next(v for k, v in official[n].items() if "ndcg" in k.lower() and isinstance(v, (int, float))) if any(
        "ndcg" in k.lower() and isinstance(v, (int, float)) for k, v in official[n].items()) else None
    res.setdefault("official_nDCG@10", {})[n] = off
nd = lambda s, ks: {k: s[k]["nDCG@10"] for k in ks}
res["tests"] = {"E-A (primary)": paired_test(nd(S["E"], keys), nd(S["A"], keys), cl, n=10000),
                "E-B (secondary)": paired_test(nd(S["E"], keys), nd(S["B"], keys), cl, n=10000)}
for n, (x, y) in {"E-A (primary)": ("E", "A"), "E-B (secondary)": ("E", "B")}.items():
    t = res["tests"][n]; t["relative"] = round(t["delta"] / res["metrics"][y]["nDCG@10"], 4)
    t["delta_other_metrics"] = {m: round(res["metrics"][x][m] - res["metrics"][y][m], 5) for m in M[1:]}
turn, ev = {}, {}
for d in DOMS:
    conv = {}
    for t in D.track2(R, d, "dev"): conv.setdefault(t.group, []).append(t)
    for ts in conv.values():
        seen = set()
        for t in sorted(ts, key=lambda x: int(x.tid.rsplit("_turn_", 1)[1])):
            n_ = int(t.tid.rsplit("_turn_", 1)[1]); turn[(d, t.tid)] = str(n_) if n_ < 5 else "5+"
            ev[(d, t.tid)] = "first turn" if n_ == 1 else ("gold reused from earlier turns" if t.gold & seen else "only new gold"); seen |= t.gold
res["per_domain_nDCG@10"] = {d: {"topics": sum(k[0] == d for k in keys), **{n: round(float(np.mean([s[k]["nDCG@10"] for k in keys if k[0] == d])), 4) for n, s in S.items()}} for d in DOMS}
for lab_name, lab in (("by_turn", turn), ("by_evidence", ev)):
    g = {}
    for v in sorted({lab[k] for k in keys}):
        sk = [k for k in keys if lab[k] == v]; g[v] = {"topics": len(sk), **{n: round(macro(s, sk, "nDCG@10"), 4) for n, s in S.items()}}
        for nm, (x, y) in (("E-A", ("E", "A")), ("E-B", ("E", "B"))):
            r = paired_test(nd(S[x], sk), nd(S[y], sk), cl, n=2000); g[v][f"{nm}_delta"] = round(r["delta"], 4); g[v][f"{nm}_ci95"] = [round(z, 4) for z in r["ci95"]]
    res[lab_name] = g
metas = [json.load(open(p)) for p in glob.glob(f"{K}/meta_*.json")]
res["inference"] = {"topics": sum(m["topics"] for m in metas), "pairs": sum(sum(v["pairs"] for v in m["per_domain"].values()) for m in metas),
                    "gpu_seconds": round(sum(m["wall_s"] for m in metas), 1), "s_per_topic_per_gpu": round(sum(m["wall_s"] for m in metas) / max(1, sum(m["topics"] for m in metas)), 3),
                    "devices": sorted({m["device"] for m in metas})}
os.makedirs(OUT, exist_ok=True); json.dump(res, open(f"{OUT}/dev_eval.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("topics", "conversations", "metrics", "official_nDCG@10")}, indent=1))
print({k: (round(v["delta"], 4), [round(x, 4) for x in v["ci95"]], v["p_randomization"], v["relative"]) for k, v in res["tests"].items()})
