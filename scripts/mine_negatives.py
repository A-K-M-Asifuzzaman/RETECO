"""Mine constraint-typed negatives for every TRAIN topic of the three trainable sub-tracks.
Output JSONL rows: {domain, tid, group, sub, gold, neg: {QH, NM, TEMP, SIB, CTX, RND}}"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco import data as D
from reteco.evaluation import read_run
from reteco.negatives import calibrate_rho, mine
from reteco.temporal import intervals

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--emb", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--depth", type=int, default=200)
a = ap.parse_args()
rng = np.random.default_rng(20270101)
stats = collections.Counter()
top = lambda run, t, k: sorted(run.get(t, {}), key=run[t].get, reverse=True)[:k] if t in run else []
with open(a.out, "w") as f:
    for track, subs in [("track1_tempo", [("1a", "1a_hyb"), ("1b", "1b_hyb")]), ("track2_recor", [("2a", "2a_hist_hyb")])]:
        for dom in sorted(os.listdir(f"{a.data}/{track}")):
            ids, texts = D.corpus(a.data, track, dom); pos = {d: i for i, d in enumerate(ids)}; text = dict(zip(ids, texts))
            E = np.concatenate([np.load(s) for s in sorted(glob.glob(f"{a.emb}/{track}/{dom}/shard_*.npy"))]).astype(np.float32)
            anchors = {}
            if track == "track1_tempo":  # training-time only: query-derived guidance anchors (not privileged)
                for l in open(f"{a.data}/{track}/{dom}/guidance_train.jsonl"):
                    g = json.loads(l); qg = g["query_guidance"]
                    anchors[g["id"]] = " ; ".join(qg.get("key_time_anchors", []) + qg.get("query_temporal_signals", []))
            for sub, view in subs:
                if track == "track1_tempo":
                    topics = D.track1(a.data, dom, "train", steps=(sub == "1b"))
                else:
                    topics = D.track2(a.data, dom, "train")
                run = read_run(f"{a.runs}/{track}/{dom}/run_{view}_train.trec")
                ctx = read_run(f"{a.runs}/{track}/{dom}/run_2a_hyb_train.trec") if track == "track2_recor" else {}
                rho = calibrate_rho(E, [[pos[g] for g in t.gold if g in pos] for t in topics])
                groups = collections.defaultdict(list)
                for t in topics: groups[t.group].append(t)
                for t in topics:
                    sib = set().union(*[s.gold for s in groups[t.group] if s.tid != t.tid] or [set()]) if sub != "1a" else set()
                    qi = intervals(t.query + " " + (t.step or "") + " " + anchors.get(t.group, "")) if track == "track1_tempo" else []
                    neg = mine(top(run, t.tid, a.depth), t.gold, sib, top(ctx, t.tid, 50), pos, E, rho, qi, text, rng, len(ids), ids)
                    for k, v in neg.items():
                        if not k.startswith("_"): stats[f"{sub}:{k}:nonempty"] += bool(v); stats[f"{sub}:{k}:total"] += len(v)
                    stats[f"{sub}:topics"] += 1
                    f.write(json.dumps({"domain": dom, "tid": t.tid, "group": t.group, "sub": sub, "gold": sorted(t.gold),
                                        "rho": neg.pop("_prox_nm_min")[0], "neg": neg}) + "\n")
            print("mined", track, dom, flush=True)
json.dump(dict(stats), open(a.out.replace(".jsonl", "_stats.json"), "w"), indent=1)
for sub in ("1a", "1b", "2a"):
    n = stats[f"{sub}:topics"]
    print(sub, n, {k: f"{stats[f'{sub}:{k}:nonempty'] / n:.0%} nonempty, mean {stats[f'{sub}:{k}:total'] / n:.1f}" for k in ("QH", "NM", "TEMP", "SIB", "CTX", "RND")})
