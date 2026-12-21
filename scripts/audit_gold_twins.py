"""Unjudged exact copies ("twins") of gold passages: false negatives for mining, and a cap on measurable nDCG.
A twin of t's gold = same text ignoring whitespace, different id, not gold for t. Uses texts and qrels, never id patterns."""
import collections, json, os, sys
sys.path.insert(0, "src")
from reteco import data as D
from reteco.evaluation import read_run
root = sys.argv[1]; out = {}
for tr, subs in (("track1_tempo", [("1a", "1a_hyb", False), ("1b", "1b_hyb", True)]), ("track2_recor", [("2a", "2a_hist_hyb", None)])):
    c = collections.defaultdict(collections.Counter)
    for dom in sorted(os.listdir(f"{root}/{tr}")):
        ids, tx = D.corpus(root, tr, dom); key = {i: hash("".join(t.split())) for i, t in zip(ids, tx)}; same = collections.defaultdict(set)
        for i, k in key.items(): same[k].add(i)
        for sub, view, steps in subs:
            ts = D.track1(root, dom, "train", steps) if tr == "track1_tempo" else D.track2(root, dom, "train")
            run = read_run(f"results/hybrid/{tr}/{dom}/run_{view}_train.trec")
            for t in ts:
                tw = set().union(*[same[key[g]] for g in t.gold if g in key] or [set()]) - t.gold
                top = sorted(run.get(t.tid, {}), key=run.get(t.tid, {}).get, reverse=True)[:10]
                x = c[sub]; x["topics"] += 1; x["topics_with_unjudged_gold_twin"] += bool(tw)
                x["top10_false_positives"] += sum(d not in t.gold for d in top); x["top10_fp_that_are_gold_twins"] += len(tw & set(top))
    out |= {k: dict(v) for k, v in c.items()}
print(json.dumps(out, indent=1))
