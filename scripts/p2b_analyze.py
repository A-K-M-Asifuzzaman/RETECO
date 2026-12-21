"""Phase 2B analysis: per-system summaries, paired comparisons and judge validation.
Inputs are the judge outputs (<dir>/<system>.scores.jsonl, one dir per judge) and metric outputs
(<dir>/<system>.metrics.jsonl). Statistics: reteco.stats.paired_test (bootstrap clustered by conversation, stratified
by domain, domain-macro statistic, 10,000 resamples) with Holm correction within each comparison family.
usage:
  p2b_analyze.py summary  --judges J1=dir [J2=dir] --metrics dir --systems a b c --out file.json
  p2b_analyze.py compare  --judges J1=dir [J2=dir] --metrics dir --pairs a:b c:b --out file.json
  p2b_analyze.py validate --judges J1=dir [J2=dir] --metrics dir --out file.json      (perturbation sets)
  p2b_analyze.py breakdown --judges J1=dir --metrics dir --systems a b --data DIR --out file.json
      (per domain, per turn depth T1..T5+, and per evidence-length decile: the compression trigger in the pre-registration)"""
import argparse, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.judge import DIMENSIONS, normalize  # noqa: E402
from reteco.stats import holm, paired_test  # noqa: E402

DIMS = list(DIMENSIONS)
TARGETS = {"TRUNC": ["completeness"], "PREV": ["relevance", "completeness", "coherence"], "SWAP": DIMS,
           "UNSUP": ["faithfulness", "relevance"], "FACTERR": ["correctness", "faithfulness"]}


def load(path):
    return {(r["domain"], r["turn_id"]): r for r in map(json.loads, open(path))} if os.path.exists(path) else {}


def conv(_d, tid):
    return tid.rsplit("_turn_", 1)[0]


def per_turn(judge, metric, system, jdir, mdir):
    """{(domain, tid): value} for one quantity: judge macro / a judge dimension / a metric field."""
    if judge:
        s = load(f"{jdir}/{system}.scores.jsonl")
        if metric == "macro":
            out = {}
            for k, r in s.items():
                v = [r["score"].get(d) for d in DIMS]
                if all(x is not None for x in v):
                    out[k] = sum(normalize(x) for x in v) / len(v)
            return out
        field, dim = metric.split(":") if ":" in metric else ("score", metric)
        return {k: normalize(r[field][dim]) for k, r in s.items() if r[field].get(dim) is not None}
    m = load(f"{mdir}/{system}.metrics.jsonl")
    return {k: r[metric] for k, r in m.items() if r.get(metric) is not None}


def means(v):
    by = collections.defaultdict(list)
    for (d, _), x in v.items():
        by[d].append(x)
    return {"turn_mean": round(sum(v.values()) / len(v), 4) if v else None,
            "domain_macro": round(sum(sum(x) / len(x) for x in by.values()) / len(by), 4) if by else None, "n": len(v)}


QUANT = [("judge", "macro")] + [("judge", d) for d in DIMS] + [("judge", f"expected:{d}") for d in DIMS] + \
        [("metric", m) for m in ("nli_support", "nli_contradicted", "rougeL", "meteor", "bertscore", "words")]


def summary(a, judges):
    out = {}
    for s in a.systems:
        out[s] = {}
        for kind, q in QUANT:
            if kind == "judge":
                for jn, jd in judges.items():
                    out[s][f"{jn}:{q}"] = means(per_turn(True, q, s, jd, None))
            else:
                out[s][q] = means(per_turn(False, q, s, None, a.metrics))
    return out


def compare(a, judges):
    out, fam = {}, {}
    for pair in a.pairs:
        x, y = pair.split(":")
        out[pair] = {}
        for kind, q in [("judge", "macro")] + [("judge", d) for d in DIMS] + [("metric", "nli_support"), ("metric", "rougeL"), ("metric", "bertscore")]:
            for jn, jd in (judges.items() if kind == "judge" else [("", None)]):
                vx, vy = per_turn(kind == "judge", q, x, jd, a.metrics), per_turn(kind == "judge", q, y, jd, a.metrics)
                keys = vx.keys() & vy.keys()
                if not keys:
                    continue
                r = paired_test({k: vx[k] for k in keys}, {k: vy[k] for k in keys}, cluster_of=conv, macro="domain")
                name = f"{jn}:{q}" if jn else q
                out[pair][name] = r
                fam.setdefault(name, {})[pair] = r["p_randomization"]
    for name, ps in fam.items():  # Holm across the registered pairs, separately for each quantity
        for pair, rej in holm(ps).items():
            out[pair][name]["holm_reject"] = rej
    return out


def validate(a, judges):
    out = {}
    for jn, jd in judges.items():
        ref = load(f"{jd}/REF.scores.jsonl")
        out[jn] = {"REF_mean": {d: round(sum(normalize(r["score"][d]) for r in ref.values() if r["score"][d]) / len(ref), 3) for d in DIMS}}
        for p, tgt in TARGETS.items():
            s = load(f"{jd}/{p}.scores.jsonl")
            if not s:
                continue
            res = {}
            for d in DIMS:
                ks = [k for k in s if k in ref and s[k]["score"][d] is not None and ref[k]["score"][d] is not None]
                acc = sum(1.0 if ref[k]["score"][d] > s[k]["score"][d] else 0.5 if ref[k]["score"][d] == s[k]["score"][d] else 0.0 for k in ks) / len(ks)
                ke = [k for k in ks if s[k]["expected"][d] is not None and ref[k]["expected"][d] is not None]
                acc_e = sum(1.0 if ref[k]["expected"][d] > s[k]["expected"][d] else 0.5 if ref[k]["expected"][d] == s[k]["expected"][d] else 0.0 for k in ke) / max(1, len(ke))
                delta = sum(normalize(ref[k]["score"][d]) - normalize(s[k]["score"][d]) for k in ks) / len(ks)
                res[d] = {"targeted": d in tgt, "pairwise_acc": round(acc, 3), "pairwise_acc_expected": round(acc_e, 3), "mean_drop": round(delta, 3), "n": len(ks)}
            out[jn][p] = res
    if a.metrics:  # the NLI check must also separate REF from the faithfulness perturbations
        ref = load(f"{a.metrics}/REF.metrics.jsonl"); out["nli"] = {}
        for p in TARGETS:
            s = load(f"{a.metrics}/{p}.metrics.jsonl")
            ks = [k for k in s if k in ref and s[k]["nli_support"] is not None and ref[k]["nli_support"] is not None]
            if ks:
                out["nli"][p] = {"ref_support": round(sum(ref[k]["nli_support"] for k in ks) / len(ks), 3),
                                 "pert_support": round(sum(s[k]["nli_support"] for k in ks) / len(ks), 3),
                                 "pairwise_acc": round(sum(1.0 if ref[k]["nli_support"] > s[k]["nli_support"] else 0.5 if ref[k]["nli_support"] == s[k]["nli_support"] else 0.0 for k in ks) / len(ks), 3), "n": len(ks)}
    return out


def breakdown(a, judges):
    def turn_bucket(tid):  # same buckets as reteco.evaluation.turn_bucket (T1..T4, T5+)
        n = int(tid.rsplit("_turn_", 1)[1]); return "T5+" if n >= 5 else f"T{n}"
    from reteco.gen import evidence_tokens, load_turns
    ev = {}
    for d in sorted(os.listdir(f"{a.data}/track2_recor")):
        for t in load_turns(a.data, d, "train"):
            ev[(t.domain, t.tid)] = evidence_tokens(t)
    out = {}
    for s in a.systems:
        out[s] = {}
        qs = [(True, "macro", jn, jd) for jn, jd in judges.items()] + [(True, d, jn, jd) for jn, jd in judges.items() for d in DIMS] + \
             [(False, "nli_support", "", None), (False, "words", "", None)]
        for is_j, q, jn, jd in qs:
            v = per_turn(is_j, q, s, jd, a.metrics)
            if not v:
                continue
            keys = sorted(v, key=lambda k: ev[k]); cut = [keys[int(i * len(keys) / 10)] for i in range(10)]
            dec = {k: max(i for i, c in enumerate(cut) if ev[k] >= ev[c]) for k in keys}
            groups = {"domain": lambda k: k[0], "turn": lambda k: turn_bucket(k[1]), "evidence_decile": lambda k: dec[k]}
            name = f"{jn}:{q}" if jn else q
            out[s][name] = {g: {str(b): round(sum(v[k] for k in v if f(k) == b) / sum(1 for k in v if f(k) == b), 4)
                                for b in sorted({f(k) for k in v})} for g, f in groups.items()}
            out[s][name]["evidence_decile_min_tokens"] = {str(i): ev[c] for i, c in enumerate(cut)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["summary", "compare", "validate", "breakdown"])
    ap.add_argument("--judges", nargs="+", default=[]); ap.add_argument("--metrics", default="")
    ap.add_argument("--systems", nargs="*", default=[]); ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--data", default="data/reteco_v1.1")
    a = ap.parse_args()
    judges = dict(j.split("=", 1) for j in a.judges)
    res = {"summary": summary, "compare": compare, "validate": validate, "breakdown": breakdown}[a.mode](a, judges)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
