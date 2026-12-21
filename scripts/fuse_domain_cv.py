"""Side experiment (Phase 1B, standard engineering, no research claim): domain-aware RRF weights for Track 2a.
Same four inputs and weight grid as the frozen Phase 1A first stage. For each held-out fold, per-domain weights maximize
  (sum of the domain's training-topic nDCG@10 + n0 * global domain-macro nDCG@10) / (n_domain_topics + n0),
which shrinks small domains toward the global weights (n0 = inf is the global first stage itself). n0 is chosen by an
inner leave-one-fold-out over the four training folds from {0, 10, 30, 100, inf}. Selection uses each input's top 100
(the Phase 1A fitting shortcut); the selected weights are then applied at full depth, as the frozen system is.
TRAIN only; no dev. Output: results/phase1b/domain_fusion/."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuse_cv import DATA, fuse, load, ndcg
sys.path.insert(0, "src")
from reteco import data as D
from reteco.evaluation import per_topic, read_qrels, read_run, write_run
from reteco.stats import holm, paired_test
import itertools
TR, OUT, N0 = "track2_recor", "results/phase1b/domain_fusion", [0, 10, 30, 100, float("inf")]
c = json.load(open("results/phase1a/first_stage/2a_fs.json")); inputs = [i.split(":") for i in c["inputs"]]
folds = json.load(open("configs/folds_train_v1.json"))[TR]; L = load(inputs, TR, "train", 1000)
keys, gold, fold, qrels = [], {}, {}, {}
for dom in sorted(os.listdir(f"{DATA}/{TR}")):
    qrels[dom] = read_qrels(f"{DATA}/{TR}/{dom}/qrels_train.txt")
    for t in D.track2(DATA, dom, "train"):
        k = (dom, t.tid); keys.append(k); gold[k] = {d for d, r in qrels[dom][t.tid].items() if r > 0}; fold[k] = folds[dom][t.group]
ws = [w for w in itertools.product((0.0, 0.25, 0.5, 1.0), repeat=len(inputs)) if max(w) == 1.0]
V = np.array([[ndcg(fuse([x[:100] for x in L[k]], w, 10), gold[k]) for k in keys] for w in ws])     # [n_w, n_topics]
doms = sorted({k[0] for k in keys}); dom_idx = np.array([doms.index(k[0]) for k in keys]); F = np.array([fold[k] for k in keys])


def fit(mask, n0):
    """{domain: weight index} chosen on topics in mask."""
    S = np.stack([V[:, mask & (dom_idx == j)].sum(1) for j in range(len(doms))], 1)          # [n_w, n_dom]
    n = np.array([(mask & (dom_idx == j)).sum() for j in range(len(doms))])
    M = (S / np.maximum(n, 1)).mean(1)                                                       # global domain-macro
    if n0 == float("inf"):
        return {d: int(M.argmax()) for d in doms}
    return {d: int(((S[:, j] + n0 * M) / max(n[j] + n0, 1)).argmax()) for j, d in enumerate(doms)}


def macro(idx_mask, vals):
    return float(np.mean([vals[idx_mask & (dom_idx == j)].mean() for j in range(len(doms)) if (idx_mask & (dom_idx == j)).any()]))


picks, oof_w = {}, {}
for f in range(5):
    tr = F != f; inner = {}
    for n0 in N0:
        v = np.zeros(len(keys))
        for g in sorted(set(F[tr])):
            sel = fit(tr & (F != g), n0); m = tr & (F == g)
            v[m] = [V[sel[keys[i][0]], i] for i in np.where(m)[0]]
        inner[n0] = macro(tr, v)
    best = max(N0, key=lambda n: (round(inner[n], 6), n))                                   # ties -> more shrinkage
    sel = fit(tr, best); picks[f] = {"n0": best, "inner_oof": {str(n): round(x, 5) for n, x in inner.items()},
                                    "weights": {d: list(ws[i]) for d, i in sel.items()}}
    for i in np.where(F == f)[0]: oof_w[keys[i]] = ws[sel[keys[i][0]]]
runs = {}
for (dom, tid), w in oof_w.items(): runs.setdefault(dom, {})[tid] = fuse(L[(dom, tid)], w)
cl = lambda d, t: t.rsplit("_turn_", 1)[0]
def scored(run_by_dom):
    return {(d, t): m for d in run_by_dom for t, m in per_topic(qrels[d], run_by_dom[d]).items()}
def asrun(r): return {d: {t: {x: -i for i, x in enumerate(l)} for t, l in v.items()} for d, v in r.items()}
sys_ = {"domain_fusion": scored(asrun(runs)),
        "first_stage": scored({d: read_run(f"results/phase1b/first_stage_oof/{TR}/{d}/run_2a_fs_oof_train.trec") for d in doms}),
        "bm25_hist": scored({d: read_run(f"results/phase1a/bm25/{TR}/{d}/run_2a_hist_train.trec") for d in doms})}
agg = lambda s, m: float(np.mean([np.mean([v[m] for (d, t), v in s.items() if d == x]) for x in doms]))
res = {"inputs": c["inputs"], "n0_grid": [str(n) for n in N0], "folds": picks,
       "metrics": {n: {m: round(agg(s, m), 5) for m in ("nDCG@10", "MRR", "R@10", "R@100")} for n, s in sys_.items()},
       "per_domain_nDCG@10_exploratory": {n: {x: round(float(np.mean([v["nDCG@10"] for (d, t), v in s.items() if d == x])), 4) for x in doms} for n, s in sys_.items()}}
tests = {}
for b in ("first_stage", "bm25_hist"):
    A = {k: v["nDCG@10"] for k, v in sys_["domain_fusion"].items()}; B = {k: v["nDCG@10"] for k, v in sys_[b].items()}
    tests[f"domain_fusion_vs_{b}"] = paired_test(A, B, cl, n=10000)
for n, h in holm({k: v["p_randomization"] for k, v in tests.items()}).items(): tests[n]["holm_reject"] = h
res["tests"] = tests
os.makedirs(OUT, exist_ok=True); json.dump(res, open(f"{OUT}/2a_domain_fusion.json", "w"), indent=1)
for d, r in runs.items():
    os.makedirs(f"{OUT}/{TR}/{d}", exist_ok=True); write_run(f"{OUT}/{TR}/{d}/run_2a_domfuse_oof_train.trec", r, "2a_domfuse_oof")
print(json.dumps({k: res[k] for k in ("metrics",)}, indent=1))
print({f: (p["n0"], p["inner_oof"]) for f, p in picks.items()})
print({k: (round(v["delta"], 4), [round(x, 4) for x in v["ci95"]], round(v["p_randomization"], 4), v["holm_reject"]) for k, v in tests.items()})
