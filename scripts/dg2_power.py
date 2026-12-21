"""Can gate DG-2 see its own +0.01 nDCG@10 threshold? 95% CI half-widths of paired differences between REAL system pairs on TRAIN,
on folds {0,1} (the planned pilot) and on all five folds. A true effect smaller than the half-width usually cannot exclude zero."""
import json, os, sys
sys.path.insert(0, "src")
from reteco import data as D
from reteco.evaluation import per_topic, read_qrels, read_run
from reteco.stats import paired_test
R, P = "data/reteco_v1.1", "results/phase1a"; folds = json.load(open("configs/folds_train_v1.json")); out = {}
PAIRS = {"1a": (("bge:1a_plan", "bge:1a_clean"), ("first_stage:1a_fs", "bge:1a_clean")), "1b": (("bge:1b_stepfirst", "bge:1b_clean"), ("first_stage:1b_fs", "bge:1b_clean")),
         "2a": (("first_stage:2a_fs", "bm25:2a_hist"), ("bge:2a_hist", "bm25:2a_hist"))}
for sub, pairs in PAIRS.items():
    tr = "track1_tempo" if sub[0] == "1" else "track2_recor"
    for a, b in pairs:
        A, B, grp = {}, {}, {}
        for dom in os.listdir(f"{R}/{tr}"):
            q = read_qrels(f"{R}/{tr}/{dom}/{'qrels_steps' if sub == '1b' else 'qrels'}_train.txt")
            for X, s in ((A, a), (B, b)):
                d, v = s.split(":"); X |= {(dom, t): m["nDCG@10"] for t, m in per_topic(q, read_run(f"{P}/{d}/{tr}/{dom}/run_{v}_train.trec")).items()}
            for t in (D.track1(R, dom, "train", sub == "1b") if sub[0] == "1" else D.track2(R, dom, "train")): grp[(dom, t.tid)] = t.group
        for name, fs in (("folds 0-1", {0, 1}), ("all folds", set(range(5)))):
            k = [x for x in grp if folds[tr][x[0]][grp[x]] in fs]
            r = paired_test({x: A[x] for x in k}, {x: B[x] for x in k}, lambda d, t: grp[(d, t)], n=3000)
            out[f"{sub} {a} - {b}, {name}"] = {"half_width": round((r["ci95"][1] - r["ci95"][0]) / 2, 4), "n_topics": r["n_topics"], "n_clusters": r["n_clusters"]}
print(json.dumps(out, indent=1))
