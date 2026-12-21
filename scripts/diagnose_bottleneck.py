"""Where is nDCG@10 lost? TRAIN split, label-based oracles on one run per sub-track.
 oracle@k   : perfect reranking of the run's top-k (upper bound for ANY reranker at that depth)
 recall loss: 1 - oracle@k ; ranking loss: oracle@k - actual
 slices     : 1a/1b by explicit dates in the query; 2a by turn and by whether the turn has only new / only reused gold
usage: diagnose_bottleneck.py RUN_DIR sub:view ..."""
import collections, json, os, sys
from math import log2
import numpy as np
sys.path.insert(0, "src")
from reteco import data as D
from reteco.evaluation import read_qrels, read_run
from reteco.temporal import intervals
R = "data/reteco_v1.1"; dcg = lambda h: sum(1 / log2(i + 2) for i in h); out = {}
for spec in sys.argv[2:]:
    sub, view = spec.split(":"); tr = "track1_tempo" if sub[0] == "1" else "track2_recor"; rows = []
    for dom in sorted(os.listdir(f"{R}/{tr}")):
        q = read_qrels(f"{R}/{tr}/{dom}/{'qrels_steps' if sub == '1b' else 'qrels'}_train.txt"); run = read_run(f"{sys.argv[1]}/{tr}/{dom}/run_{view}_train.trec")
        seen = collections.defaultdict(set)
        for t in (D.track1(R, dom, "train", sub == "1b") if sub[0] == "1" else D.track2(R, dom, "train")):
            g = {d for d, x in q[t.tid].items() if x > 0}; r = run.get(t.tid, {}); top = sorted(r, key=r.get, reverse=True); ideal = dcg(range(min(10, len(g))))
            m = {"ndcg": dcg(i for i, d in enumerate(top[:10]) if d in g) / ideal}
            for k in (10, 50, 100, 200, 1000): m[f"oracle@{k}"] = dcg(range(min(10, len(g & set(top[:k]))))) / ideal
            if sub[0] == "1": s = ["dated query" if intervals(t.query + " " + (t.step or "")) else "undated query"]
            else:
                new, old = g - seen[t.group], g & seen[t.group]; s = [f"turn {min(int(t.tid.rsplit('_', 1)[1]), 5)}"]
                if int(t.tid.rsplit("_", 1)[1]) > 1: s.append("follow-up: " + ("only new gold" if not old else "only reused gold" if not new else "mixed"))
                seen[t.group] |= g
            rows.append((dom, m, s))
    def mac(rs):
        by = collections.defaultdict(list); [by[d].append(m) for d, m, _ in rs]
        return {k: round(float(np.mean([np.mean([m[k] for m in v]) for v in by.values()])), 4) for k in rs[0][1]} | {"n": len(rs)}
    a = mac(rows); a |= {"loss_recall@100": round(1 - a["oracle@100"], 4), "loss_ranking@100": round(a["oracle@100"] - a["ndcg"], 4)}
    out[sub] = {"all": a, "slices": {s: mac([r for r in rows if s in r[2]]) for s in sorted({s for r in rows for s in r[2]})}}
print(json.dumps(out, indent=1))
