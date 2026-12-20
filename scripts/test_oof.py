"""Paired clustered test of an out-of-fold fusion (fuse_cv.py fit) against one of its inputs, or another fusion's OOF. TRAIN only.
usage: test_oof.py FUSION.json (INPUT_DIR:VIEW | OTHER.json) OUT.json"""
import json, os, sys
sys.path.insert(0, "src")
from reteco.evaluation import per_topic, read_qrels, read_run
from reteco.stats import paired_test
R = "data/reteco_v1.1"; c = json.load(open(sys.argv[1])); sub = c["sub"]; tr = "track1_tempo" if sub[0] == "1" else "track2_recor"
key = lambda d: {tuple(k.split("|", 1)): v for k, v in d["oof_per_topic"].items()}
A, B = key(c), {}
if sys.argv[2].endswith(".json"): B = key(json.load(open(sys.argv[2])))
else:
    d, v = sys.argv[2].split(":")
    for dom in os.listdir(f"{R}/{tr}"):
        q = read_qrels(f"{R}/{tr}/{dom}/{'qrels_steps' if sub == '1b' else 'qrels'}_train.txt")
        B |= {(dom, t): m["nDCG@10"] for t, m in per_topic(q, read_run(f"{d}/{tr}/{dom}/run_{v}_train.trec")).items()}
cl = lambda d, t: t.rsplit("_step", 1)[0] if sub == "1b" else t.rsplit("_turn_", 1)[0] if sub == "2a" else t
r = {"a": sys.argv[1], "b": sys.argv[2], **paired_test(A, B, cl, n=5000)}; json.dump(r, open(sys.argv[3], "w"), indent=1)
print(sub, sys.argv[2].split("/")[-1], round(r["delta"], 4), [round(x, 4) for x in r["ci95"]], "p", round(r["p_randomization"], 4))
