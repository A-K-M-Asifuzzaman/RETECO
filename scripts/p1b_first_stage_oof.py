"""Phase 1B candidate pool and baseline for 2a: the frozen Phase 1A first stage, scored strictly out of fold
(each fold fused with the weights its four other folds picked). TRAIN only.
2a_fs.json's OOF (0.47869) fused each input's top 100 only (a fit-time shortcut). The frozen system as applied fuses
full depth-1000 lists; that is the pool and baseline here. Both are computed, and the shortcut must match 2a_fs.json exactly."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuse_cv import DATA, fuse, load, macro, ndcg
sys.path.insert(0, "src")
from reteco import data as D
from reteco.evaluation import read_qrels, write_run
c = json.load(open("results/phase1a/first_stage/2a_fs.json")); tr = "track2_recor"; OUT = "results/phase1b/first_stage_oof"
folds = json.load(open("configs/folds_train_v1.json"))[tr]; L = load([i.split(":") for i in c["inputs"]], tr, "train", 1000)
runs, val, short = {}, {}, {}
for dom in sorted(os.listdir(f"{DATA}/{tr}")):
    q = read_qrels(f"{DATA}/{tr}/{dom}/qrels_train.txt")
    for t in D.track2(DATA, dom, "train"):
        r = fuse(L[(dom, t.tid)], c["fold_picks"][folds[dom][t.group]])
        g = {d for d, x in q[t.tid].items() if x > 0}; w = c["fold_picks"][folds[dom][t.group]]
        runs.setdefault(dom, {})[t.tid] = r; val[(dom, t.tid)] = ndcg(r, g); short[(dom, t.tid)] = ndcg(fuse([x[:100] for x in L[(dom, t.tid)]], w, 10), g)
ref = {tuple(k.split("|", 1)): v for k, v in c["oof_per_topic"].items()}
assert val.keys() == ref.keys() and max(abs(round(short[k], 5) - ref[k]) for k in ref) < 1e-5, "OOF first stage not reproduced"
for dom, r in runs.items():
    os.makedirs(f"{OUT}/{tr}/{dom}", exist_ok=True); write_run(f"{OUT}/{tr}/{dom}/run_2a_fs_oof_train.trec", r, "2a_fs_oof")
res = {"oof_nDCG@10_full_depth": round(macro(val, val), 5), "oof_nDCG@10_top100_inputs": round(macro(short, short), 5), "n_topics": len(val),
       "per_topic_full_depth": {f"{d}|{t}": round(v, 5) for (d, t), v in val.items()}}
json.dump(res, open(f"{OUT}/2a_fs_oof.json", "w")); print({k: v for k, v in res.items() if not k.startswith("per_")})
