"""Phase 1B analysis (TRAIN only). Rebuilds every reranked run from the Kaggle raw scores: the first-stage top-k reordered
by score (stable), then the first stage's own tail. Baseline = the frozen first stage, full depth, out of fold.
  probe DIR [DIR ...]        : every unit found, on its own held-out topics, vs the first stage on the same topics
  full  DIR PREFIX           : units PREFIX_{A,B,C}_f{0..4} -> pooled OOF; primary B-C, Holm family of secondaries
Aggregation = official: per-topic scores, mean within domain, mean over domains. Clusters = conversations.
Diagnostic only: equal-weight RRF of the reranked list with the first stage ("+fs")."""
import glob, gzip, json, os, sys
import numpy as np
sys.path.insert(0, "src")
from reteco.evaluation import per_topic, read_qrels, read_run
from reteco.stats import holm, paired_test
R, TR, FS = "data/reteco_v1.1", "track2_recor", "results/phase1b/first_stage_oof"
DOMS = sorted(os.listdir(f"{R}/{TR}"))
qrels = {d: read_qrels(f"{R}/{TR}/{d}/qrels_train.txt") for d in DOMS}
fs = {d: {t: sorted(s, key=s.get, reverse=True) for t, s in read_run(f"{FS}/{TR}/{d}/run_2a_fs_oof_train.trec").items()} for d in DOMS}
cl = lambda d, t: t.rsplit("_turn_", 1)[0]
M = ("nDCG@10", "MRR", "R@10", "R@100")


def score_lists(lists):
    """{(d,t): ranked list} -> {(d,t): metrics}"""
    out = {}
    for d in DOMS:
        run = {t: {x: -i for i, x in enumerate(l)} for (dd, t), l in lists.items() if dd == d}
        if run: out |= {(d, t): m for t, m in per_topic({t: qrels[d][t] for t in run}, run).items()}
    return out


def unit_lists(u):
    sc = json.load(gzip.open(f"{u}/scores.json.gz", "rt")); rr, fused = {}, {}
    for key, s in sc.items():
        d, t = key.split("|", 1); base = fs[d][t]; head = base[:len(s)]
        assert set(head) == set(s), f"candidate mismatch {u} {key}"
        order = [head[i] for i in np.argsort(-np.array([s[x] for x in head]), kind="stable")]
        rr[(d, t)] = order + base[len(s):]
        f = {}
        for l in (rr[(d, t)], base):
            for r, x in enumerate(l): f[x] = f.get(x, 0.0) + 1 / (61 + r)
        fused[(d, t)] = sorted(f, key=f.get, reverse=True)
    return rr, fused


macro = lambda m, k: float(np.mean([np.mean([v[k] for (d, t), v in m.items() if d == x]) for x in DOMS if any(d == x for d, _ in m)]))
nd = lambda m: {k: v["nDCG@10"] for k, v in m.items()}
FSM = score_lists({(d, t): l for d in DOMS for t, l in fs[d].items()})
sub = lambda m, keys: {k: m[k] for k in keys}

if __name__ != "__main__" or sys.argv[1] == "diag": pass
elif sys.argv[1] == "probe":
    res = {}
    for u in sorted(p for a in sys.argv[2:] for p in glob.glob(f"{a}/*") if os.path.exists(f"{p}/DONE")):
        rr, fu = unit_lists(u); A, F = score_lists(rr), score_lists(fu); B = sub(FSM, A.keys()); meta = json.load(open(f"{u}/meta.json"))
        t = paired_test(nd(A), nd(B), cl, n=10000); tf = paired_test(nd(F), nd(B), cl, n=10000)
        res[os.path.basename(u)] = {"topics": len(A), **{f"rerank_{k}": round(macro(A, k), 5) for k in M}, **{f"first_stage_{k}": round(macro(B, k), 5) for k in M},
                                    "delta_nDCG@10": round(t["delta"], 5), "ci95": [round(x, 5) for x in t["ci95"]], "p": round(t["p_randomization"], 4),
                                    "fused_nDCG@10": round(macro(F, "nDCG@10"), 5), "fused_delta": round(tf["delta"], 5), "fused_ci95": [round(x, 5) for x in tf["ci95"]],
                                    "cost": {k: meta.get(k) for k in ("train_s", "infer_s", "steps", "n_groups", "infer_pairs", "train_peak_mem_mib", "infer_peak_mem_mib", "model", "rep", "arm")}}
        print(os.path.basename(u), {k: v for k, v in res[os.path.basename(u)].items() if k != "cost"}, flush=True)
    json.dump(res, open("results/phase1b/probe_results.json", "w"), indent=1)
else:
    D, P = sys.argv[2], sys.argv[3]; S, cost = {}, {}
    for arm in "ABC":
        rr, fu = {}, {}
        for f in range(5):
            u = f"{D}/{P}_{arm}_f{f}"; a, b = unit_lists(u); rr |= a; fu |= b; cost[f"{arm}_f{f}"] = json.load(open(f"{u}/meta.json"))
        S[arm], S[arm + "+fs"] = score_lists(rr), score_lists(fu)
    S["FS"] = FSM
    assert all(S[k].keys() == FSM.keys() for k in S), "every arm must score all 2,113 topics out of fold"
    tests = {"B-C": paired_test(nd(S["B"]), nd(S["C"]), cl, n=10000)}
    sec = {"B-A": ("B", "A"), "C-A": ("C", "A"), "A-FS": ("A", "FS"), "B-FS": ("B", "FS"), "C-FS": ("C", "FS")}
    for n, (x, y) in sec.items(): tests[n] = paired_test(nd(S[x]), nd(S[y]), cl, n=10000)
    for n, h in holm({n: tests[n]["p_randomization"] for n in sec}).items(): tests[n]["holm_reject"] = h
    lo, hi = tests["B-C"]["ci95"]
    rule = ("type effect beyond rank: investigate, consider more seeds" if lo > 0 else
            "drop typed negatives as the contribution" if hi < 0.01 else "inconclusive: one further seed check if budget allows")
    res = {"prefix": P, "metrics": {k: {m: round(macro(v, m), 5) for m in M} for k, v in S.items()}, "tests": tests, "decision_rule_outcome": rule,
           "per_domain_nDCG@10_exploratory": {k: {x: round(float(np.mean([v["nDCG@10"] for (d, t), v in S[k].items() if d == x])), 4) for x in DOMS} for k in ("A", "B", "C", "FS")},
           "cost": {k: {c: v.get(c) for c in ("train_s", "infer_s", "steps", "n_groups", "infer_pairs", "train_peak_mem_mib")} for k, v in cost.items()}}
    json.dump(res, open(f"results/phase1b/controlled_{P}.json", "w"), indent=1)
    print(json.dumps(res["metrics"], indent=1)); print({k: (round(v["delta"], 4), [round(x, 4) for x in v["ci95"]], round(v["p_randomization"], 4), v.get("holm_reject")) for k, v in tests.items()}); print(rule)

if __name__ == "__main__" and sys.argv[1] == "diag":   # diag DIR UNIT [UNIT ...]: why the trained reranker trails the first stage (fold-0 probe)
    from reteco import data as Dm
    turn, reuse = {}, {}
    for d in DOMS:
        conv = {}
        for t in Dm.track2(R, d, "train"): conv.setdefault(t.group, []).append(t)
        for ts in conv.values():
            seen = set()
            for t in sorted(ts, key=lambda x: int(x.tid.rsplit("_turn_", 1)[1])):
                n = int(t.tid.rsplit("_turn_", 1)[1]); turn[(d, t.tid)] = str(n) if n < 5 else "5+"
                reuse[(d, t.tid)] = "first turn" if n == 1 else ("gold reused from earlier turns" if t.gold & seen else "only new gold")
                seen |= t.gold
    out, S = {}, {}
    for u in sys.argv[3:]:
        rr, fu = unit_lists(f"{sys.argv[2]}/{u}"); S[u], S[u + "+fs"] = nd(score_lists(rr)), nd(score_lists(fu))
    keys = next(iter(S.values())).keys(); S["first_stage"] = {k: FSM[k]["nDCG@10"] for k in keys}
    for name, lab in (("by_turn", turn), ("by_gold_reuse", reuse)):
        out[name] = {}
        for g in sorted({lab[k] for k in keys}):
            ks = [k for k in keys if lab[k] == g]
            out[name][g] = {"topics": len(ks), **{s: round(float(np.mean([v[k] for k in ks])), 4) for s, v in S.items()}}
    for u in sys.argv[3:]:
        a, b = S[u], S["first_stage"]
        out[f"{u}_vs_first_stage_topics"] = {"better": sum(a[k] > b[k] + 1e-9 for k in keys), "worse": sum(a[k] < b[k] - 1e-9 for k in keys),
                                             "tied": sum(abs(a[k] - b[k]) <= 1e-9 for k in keys),
                                             "per_topic_oracle_max": round(float(np.mean([max(a[k], b[k]) for k in keys])), 4)}
        lg = [json.loads(l) for l in open(f"{sys.argv[2]}/{u}/train_log.jsonl")]
        if lg: out[f"{u}_loss"] = {"first": lg[0]["loss"], "mid": lg[len(lg) // 2]["loss"], "last": lg[-1]["loss"], "steps": lg[-1]["step"]}
    json.dump(out, open("results/phase1b/probe_diagnostics.json", "w"), indent=1); print(json.dumps(out, indent=1))
