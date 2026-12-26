"""Exploratory CPU analyses of the Phase 2C pilot (written 27 Dec 2026, after the pilot was read; no registered decision uses them).
1. Error propagation on fold 0: ORACLE (gold passages, Phase 2B design-set run) against B and BA (retrieved top 5) on the
   same 120 turns, same generator weights, decoding and metric code. The registered B-against-ORACLE test is Stage 1.
2. Retrieval coverage of System E's top 5 on folds 1-4, by turn depth, evidence reuse and domain.
usage: p2c_exploratory.py [--out results/phase2c/exploratory.json]"""
import argparse, collections, gzip, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/.."; sys.path[:0] = [HERE, f"{ROOT}/src"]
from p2b_analyze import DIMS, conv  # noqa: E402
from p2c_pilot_report import SYS, load  # noqa: E402
from reteco.stats import paired_test  # noqa: E402

O, SCREEN, JD = f"{ROOT}/results/phase2c/pilot_run/out", f"{ROOT}/results/phase2b/screen/out", f"{ROOT}/results/phase2b/judge_d/out/J1"
ORA = "S_granite42_8b_P1"


def meta(p):
    return json.load(open(p))


def compare(a, b, keys):
    """mean(a), mean(b), a - b with a 95% interval clustered by conversation."""
    k = [i for i in keys if a.get(i) is not None and b.get(i) is not None]
    one = lambda v: {("pilot", "/".join(i)): float(v[i]) for i in k}
    t = paired_test(one(a), one(b), cluster_of=conv, macro="topic", n=2000)
    return {"n": len(k), "system": round(float(np.mean([a[i] for i in k])), 4), "oracle": round(float(np.mean([b[i] for i in k])), 4),
            "difference": round(t["delta"], 4), "ci95": [round(x, 4) for x in t["ci95"]]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{ROOT}/results/phase2c/exploratory.json"); a = ap.parse_args()
    strata = {tuple(k.split("/", 1)): v for k, v in meta(f"{ROOT}/results/phase2c/evidence/train_oof_strata.json").items()}
    go = meta(f"{SCREEN}/gen/{ORA}/meta.json")
    for s in SYS.values():
        g = meta(f"{O}/gen/{s}/meta.json")
        assert (g["model"], g["model_revision"], g["decoding"], g["vllm"]) == (go["model"], go["model_revision"], go["decoding"], go["vllm"]), s
    assert meta(f"{O}/gen/{SYS['B']}/meta.json")["instruction"] == go["instruction"]  # B and ORACLE differ in the passages only
    assert meta(f"{O}/metrics_vs_gold/metrics_config.json") == meta(f"{SCREEN}/metrics/metrics_config.json")
    res = {"note": "exploratory, fold 0, uncorrected 95% intervals; no-gold turns are over-represented by design", "oracle": f"{go['model']} @ {go['model_revision']}, gold passages, prompt P1", "error_propagation": {}, "j1_40_turns": {}}
    om = load(f"{SCREEN}/metrics/{ORA}.metrics.jsonl"); oj = load(f"{JD}/{ORA}.scores.jsonl")
    val = {"unsupported_vs_gold": ("metrics_vs_gold", lambda r: 1 - r["nli_support"]), "contradicted_vs_gold": ("metrics_vs_gold", lambda r: r["nli_contradicted"]),
           "bertscore": ("metrics", lambda r: r["bertscore"]), "rougeL": ("metrics", lambda r: r["rougeL"]), "meteor": ("metrics", lambda r: r["meteor"]), "words": ("metrics", lambda r: r["words"])}
    for c, s in SYS.items():
        for n, (d, f) in val.items():
            x = {k: f(r) for k, r in load(f"{O}/{d}/{s}.metrics.jsonl").items()}; y = {k: f(om[k]) for k in x}; assert len(x) == 120
            for st in ("overall", "all", "partial", "none"):
                res["error_propagation"][f"{c} - ORACLE | {n} | {st}"] = compare(x, y, [k for k in x if st in ("overall", strata[k]["stratum"])])
        js = load(f"{O}/J1/{s}.scores.jsonl"); norm = lambda r, ds: float(np.mean([(r["score"][d] - 1) / 4 for d in ds]))
        for n, ds in (("macro", DIMS), *((d, [d]) for d in DIMS)):
            res["j1_40_turns"][f"{c} - ORACLE | {n}"] = compare({k: norm(r, ds) for k, r in js.items()}, {k: norm(oj[k], ds) for k in js}, list(js))
    # retrieval, folds 1-4, out of fold
    folds = meta(f"{ROOT}/configs/folds_train_v1.json")["track2_recor"]
    pt = {tuple(k.split("|", 1)): v for k, v in json.load(gzip.open(f"{ROOT}/results/phase1c/per_topic.json.gz"))["rerank+fs"].items()}
    f14 = [k for k in strata if folds[k[0]][re.sub(r"_turn_\d+$", "", k[1])] != 0]; assert len(f14) == 1669 and all(k in pt for k in f14)
    depth = lambda k: (lambda n: str(n) if n < 5 else "5+")(int(k[1].rsplit("_", 1)[1]))
    def cover(ks):
        c = collections.Counter(strata[k]["stratum"] for k in ks)
        return {"turns": len(ks)} | {s: round(c[s] / len(ks), 4) for s in ("all", "partial", "none")} | {m: round(float(np.mean([pt[k][m] for k in ks])), 4) for m in ("R@5", "nDCG@10")}
    grp = lambda f: {g: cover([k for k in f14 if f(k) == g]) for g in sorted({f(k) for k in f14})}
    res["retrieval_top5_folds_1_4"] = {"overall_turn_mean": cover(f14), "by_turn": grp(depth), "by_domain": grp(lambda k: k[0])}
    json.dump(res, open(a.out, "w"), indent=1)
    for sec in ("error_propagation", "j1_40_turns"):
        for k, v in res[sec].items(): print(k, v)
    print(json.dumps(res["retrieval_top5_folds_1_4"]))


if __name__ == "__main__":
    main()
