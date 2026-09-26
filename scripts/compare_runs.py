"""Paired comparison of two systems on one sub-track: clustered, domain-stratified bootstrap + randomization.
usage: compare_runs.py --data D --split dev --a DIR:VARIANT --b DIR:VARIANT [--metric nDCG@10]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.evaluation import per_topic, read_qrels, read_run
from reteco.stats import paired_test

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--metric", default="nDCG@10")
ap.add_argument("--n", type=int, default=10000)
x = ap.parse_args()
(da, va), (db, vb) = x.a.split(":"), x.b.split(":")
track = "track1_tempo" if va.startswith("1") else "track2_recor"
qf = "qrels_steps_{}.txt" if va.startswith("1b") else "qrels_{}.txt"
A, B, parent = {}, {}, {}
for dom in sorted(os.listdir(f"{x.data}/{track}")):
    pa, pb = f"{da}/{track}/{dom}/run_{va}_{x.split}.trec", f"{db}/{track}/{dom}/run_{vb}_{x.split}.trec"
    if not (os.path.exists(pa) and os.path.exists(pb)):
        continue
    q = read_qrels(f"{x.data}/{track}/{dom}/{qf.format(x.split)}")
    ma, mb = per_topic(q, read_run(pa)), per_topic(q, read_run(pb))
    for t in q:
        A[(dom, t)], B[(dom, t)] = ma[t][x.metric], mb[t][x.metric]
        parent[(dom, t)] = t.rsplit("_step", 1)[0] if va.startswith("1b") else (t.rsplit("_turn_", 1)[0] if track == "track2_recor" else t)
cl = lambda d, t: parent[(d, t)]
out = {m: paired_test(A, B, cl, macro=m, n=x.n) for m in ("domain", "topic")}
print(json.dumps({"a": x.a, "b": x.b, "split": x.split, "metric": x.metric, **out}, indent=1))
