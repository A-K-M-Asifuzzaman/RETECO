"""Upper bounds that separate 'finding the need-level evidence pool' from 'discriminating siblings within it'.

pool-oracle: the union of gold over all sibling requirements is ranked first (uniformly random order,
expected value by Monte Carlo), then nothing else. Its nDCG@10 is what a system gets that finds the
whole pool perfectly but cannot tell which requirement each document serves.
"""
import json, os, sys, random, statistics as st
from math import log2
random.seed(0)
root, split = sys.argv[1], sys.argv[2]

def ndcg10(ranking, gold):
    dcg = sum(1 / log2(i + 2) for i, d in enumerate(ranking[:10]) if d in gold)
    idcg = sum(1 / log2(i + 2) for i in range(min(10, len(gold))))
    return dcg / idcg

def pool_oracle(pool, gold, trials=200):
    pool = list(pool)
    return st.mean(ndcg10(random.sample(pool, len(pool)), gold) for _ in range(trials))

res = {"1b": [], "2a": [], "2a_prev_only": []}
for dom in sorted(os.listdir(f"{root}/track1_tempo")):
    for l in open(f"{root}/track1_tempo/{dom}/steps_{split}.jsonl"):
        steps = [set(s["gold_ids"]) for s in json.loads(l)["steps"]]
        pool = set().union(*steps)
        res["1b"] += [pool_oracle(pool, s) for s in steps]
for dom in sorted(os.listdir(f"{root}/track2_recor")):
    for c in json.load(open(f"{root}/track2_recor/{dom}/benchmark_{split}.json")):
        turns = [set(t["gold_doc_ids"]) for t in c["turns"]]
        pool = set().union(*turns)
        for i, g in enumerate(turns):
            if not g: continue
            res["2a"].append(pool_oracle(pool, g))
            prev = set().union(*turns[:i + 1])  # pool visible up to the current turn
            res["2a_prev_only"].append(pool_oracle(prev, g))
for k, v in res.items():
    print(f"{k:14s} n={len(v):5d}  pool-oracle nDCG@10 mean={st.mean(v):.4f}  share<0.8={sum(x < 0.8 for x in v) / len(v):.2%}")
