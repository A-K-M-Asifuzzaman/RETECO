"""Phase 1B negative selections: isolation and validity invariants, plus the matching report.
Needs results/phase1b/negatives/arms_2a_f*.jsonl (scripts/build_arms.py). Writes results/phase1b/negatives/validation.json."""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco import data as D
from reteco.evaluation import read_run
R, TR, N = "data/reteco_v1.1", "track2_recor", "results/phase1b/negatives"
folds = json.load(open("configs/folds_train_v1.json"))[TR]
train = {(d, t.tid): t for d in os.listdir(f"{R}/{TR}") for t in D.track2(R, d, "train")}
dev = {(d, t.tid) for d in os.listdir(f"{R}/{TR}") for t in D.track2(R, d, "dev")}
corpus = {d: set(D.corpus(R, TR, d)[0]) for d in os.listdir(f"{R}/{TR}")}
rep = {}
for f in range(5):
    rows = [json.loads(l) for l in open(f"{N}/arms_2a_f{f}.jsonl")]
    keys = {(r["domain"], r["tid"]) for r in rows}
    # isolation: train topics only, none from the held-out fold, fold label agrees with the frozen fold file
    assert keys <= train.keys() and not keys & dev, "non-train topic in a training selection"
    assert all(folds[r["domain"]][r["group"]] == r["fold"] != f for r in rows), "held-out conversation in training"
    assert all(r["group"] == train[(r["domain"], r["tid"])].group for r in rows)
    # validity: positive is gold, negatives non-gold, in the corpus, 7 distinct per arm, identical positives across arms
    nb = collections.Counter(); share = []; rk = {"B": [], "C": []}; ctype = collections.Counter(); atype = collections.Counter()
    for r in rows:
        g = train[(r["domain"], r["tid"])].gold
        assert r["pos"] in g and r["pos"] in corpus[r["domain"]]
        for arm in "ABC":
            L = r[arm]; assert len(L) == len(set(L)) == 7 and not set(L) & g and set(L) <= corpus[r["domain"]], (arm, r["tid"])
        share.append(len(set(r["B"]) & set(r["C"])) / 7)
        for arm in "BC":
            rk[arm] += [r["rank"][x] or 10 ** 6 for x in r[arm]]
        ctype.update(r["C_types"]); atype.update(r["A_types"])
    assert len({(r["domain"], r["tid"], r["pos"]) for r in rows}) == len(rows), "duplicate positive group"
    b, c = np.array(rk["B"]), np.array(rk["C"]); inb, inc = b[b <= 1000], c[c <= 1000]
    rep[f"f{f}"] = {"groups": len(rows), "topics": len(keys), "B_C_doc_overlap_mean": round(float(np.mean(share)), 3),
                    "B_rank_mean_in_pool": round(float(inb.mean()), 1), "C_rank_mean_in_pool": round(float(inc.mean()), 1),
                    "B_rank_median": float(np.median(inb)), "C_rank_median": float(np.median(inc)),
                    "C_type_share": {k: round(v / sum(ctype.values()), 3) for k, v in ctype.items()},
                    "A_type_share": {k: round(v / sum(atype.values()), 3) for k, v in atype.items()}}
# old (Phase 0, uncorrected history) vs new pool: overlap of the top-30 non-gold (QH) lists
old = {(r["domain"], r["tid"]): r["neg"]["QH"] for r in map(json.loads, open("results/negatives/train_v1.jsonl")) if r["sub"] == "2a"}
jac = []
for d in os.listdir(f"{R}/{TR}"):
    run = read_run(f"results/phase1b/first_stage_oof/{TR}/{d}/run_2a_fs_oof_train.trec")
    for t in D.track2(R, d, "train"):
        new = [x for x in sorted(run[t.tid], key=run[t.tid].get, reverse=True) if x not in t.gold][:30]
        o = old.get((d, t.tid))
        if o: jac.append(len(set(o) & set(new)) / len(set(o) | set(new)))
rep["old_vs_new_QH_jaccard_mean"] = round(float(np.mean(jac)), 3); rep["old_vs_new_topics"] = len(jac)
json.dump(rep, open(f"{N}/validation.json", "w"), indent=1)
print(json.dumps(rep)[:1500]); print("ok arms")
# final-model selection: every train topic, no dev topic, valid arm-A negatives
rows = [json.loads(l) for l in open(f"{N}/arms_2a_all.jsonl")]
keys = {(r["domain"], r["tid"]) for r in rows}
assert keys == set(train) and not keys & dev, "final selection must cover exactly the train topics"
for r in rows:
    g = train[(r["domain"], r["tid"])].gold
    assert r["pos"] in g and len(set(r["A"])) == 7 and not set(r["A"]) & g and set(r["A"]) <= corpus[r["domain"]]
print("ok arms_all", len(rows), "groups")
