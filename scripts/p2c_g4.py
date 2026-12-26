"""Automated G4 assessment (abstention) of the Phase 2C pilot. CPU, about a minute.
G4 as registered (docs/phase2c/EXECUTION_PLAN.md): the research lead reads the fold-0 BA answers and fixes the phrase list;
then the BA abstention rate is <= 15% where all gold was retrieved, and higher where none was. This script does NOT replace
the reading. It computes the two numeric conditions for five nested definitions of "abstains", fixed in
results/phase2c/g4/phrases_v1.json and committed before any rate per gold-coverage stratum was computed. The formal gate
stays unresolved. The error estimate compares the lists with one reading by the AI assistant that also wrote the lists
(ai_reading_v1.json): it is not human and not independent.
usage: p2c_g4.py [--out results/phase2c/g4/assessment.json]"""
import argparse, collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/.."; sys.path[:0] = [HERE, f"{ROOT}/src"]
from p2b_analyze import conv  # noqa: E402
from p2c_pilot_report import SENT, SYS, load  # noqa: E402
from reteco import abstention as AB  # noqa: E402
from reteco.stats import paired_test  # noqa: E402

G4, LIMIT, LISTS = f"{ROOT}/results/phase2c/g4", 0.15, ("strict", "cannot", "no_evidence", "any_remark")
PRIMARY = "strict"
P = {k: [re.compile(p, re.I) for p in v] for k, v in json.load(open(f"{G4}/phrases_v1.json"))["lists"].items()}
YESNO = re.compile(r"^(?:yes|no)\b", re.I)


def hit(text, name):
    """A list contains every list before it, so the definitions are nested."""
    return any(p.search(text) for k in LISTS[:LISTS.index(name) + 1] for p in P[k])


def full(text):
    """Complete refusal: every sentence is an abstention (rule version 1 of Amendment 1)."""
    s = [x for x in AB.SENT.split(text.strip()) if x.strip()]
    return bool(s) and all(AB.kind(x) == "abstention" for x in s)


def category(text):
    """One of five. "ambiguous" is never resolved by the code; the sensitivity analysis counts it both ways."""
    if full(text):
        return "full_refusal"
    if hit(text, "strict"):
        return "ambiguous" if YESNO.match(text) else "refusal_with_context"  # says yes or no AND that it cannot answer
    if hit(text, "no_evidence") or any(p.search(text) for p in P["ambiguous_words"]):
        return "ambiguous"
    return "partial_remark" if hit(text, "any_remark") else "substantive"


def numeric(rate):
    """The registered numeric conditions, on {stratum: BA rate}."""
    return {"all_gold_at_most_15%": rate["all"] <= LIMIT, "no_gold_higher_than_all_gold": rate["none"] > rate["all"],
            "both": rate["all"] <= LIMIT and rate["none"] > rate["all"]}


def agreement(pred, ref):
    """Counts of one list against a reading; both are {turn: bool}."""
    c = collections.Counter((pred[k], ref[k]) for k in ref)
    tp, fp, fn, tn = c[True, True], c[True, False], c[False, True], c[False, False]
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(tp / (tp + fp), 3) if tp + fp else None, "recall": round(tp / (tp + fn), 3) if tp + fn else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{G4}/assessment.json"); a = ap.parse_args()
    o = f"{ROOT}/results/phase2c/pilot_run/out"
    strat = {tuple(k.split("/", 1)): v["stratum"] for k, v in json.load(open(f"{ROOT}/results/phase2c/evidence/train_oof_strata.json")).items()}
    ans = {c: {k: r["answer"] for k, r in load(f"{o}/gen/{s}/answers.jsonl").items()} for c, s in SYS.items()}
    ST = {s: [k for k in ans["BA"] if strat[k] == s] for s in ("all", "partial", "none")}
    rate = lambda f, c: {s: sum(f[k] for k in ks) / len(ks) for s, ks in ST.items()}

    def interval(f, ks):  # 95% interval of one rate, resampling conversations
        v = {("pilot", "/".join(k)): float(f[k]) for k in ks}
        return [round(x, 4) for x in paired_test(v, dict.fromkeys(v, 0.0), cluster_of=conv, macro="topic", n=2000)["ci95"]]

    defs = {"full_refusal": full} | {n: (lambda t, n=n: hit(t, n)) for n in LISTS}
    res = {"formal_status": "UNRESOLVED: the registered gate needs the research lead's own reading of the BA answers; this is an automated assessment",
           "primary_list": PRIMARY, "turns": {s: len(v) for s, v in ST.items()}, "definitions": {}, "categories": {}}
    for n, fn in defs.items():
        f = {c: {k: fn(t) for k, t in ans[c].items()} for c in ans}
        r = {c: rate(f[c], c) for c in ans}
        res["definitions"][n] = {c: {s: {"count": sum(f[c][k] for k in ks), "rate": round(r[c][s], 4), "ci95": interval(f[c], ks)} for s, ks in ST.items()} for c in ans} | {"numeric_conditions_BA": numeric(r["BA"])}
    cat = {c: {k: category(t) for k, t in ans[c].items()} for c in ans}
    for c in ans:
        res["categories"][c] = {s: dict(collections.Counter(cat[c][k] for k in ks)) for s, ks in ST.items()}
    # ambiguous answers counted both ways, and the worst split between the strata
    base = {k: cat["BA"][k] in ("full_refusal", "refusal_with_context") for k in ans["BA"]}
    amb = {k: cat["BA"][k] == "ambiguous" for k in ans["BA"]}
    either = {k: base[k] or amb[k] for k in base}
    lo, hi = rate(base, "BA"), rate(either, "BA")
    res["ambiguity"] = {n: {"rate": {s: round(x, 4) for s, x in r.items()}, "numeric_conditions": numeric(r)} for n, r in
                        {"none_counted": lo, "all_counted": hi, "worst_case": {"all": hi["all"], "none": lo["none"]}, "best_case": {"all": lo["all"], "none": hi["none"]}}.items()}
    read = {tuple(k.split("/", 1)): v for k, v in json.load(open(f"{G4}/ai_reading_v1.json"))["labels"].items()}
    assert set(read) == set(ans["BA"])
    res["against_the_ai_reading"] = {"what": "one non-independent reading by the AI assistant, made without seeing gold coverage",
        "labels": dict(collections.Counter(read.values())),
        "reading_rates": {n: {s: round(x, 4) for s, x in r.items()} | {"numeric_conditions": numeric(r)} for n, r in
                          {w: rate({k: read[k] in w.split("+") for k in read}, "BA") for w in ("declined", "declined+unsure", "declined+unsure+partly")}.items()},
        "lists": {n: {"unsure_left_out": agreement({k: fn(ans["BA"][k]) for k in read}, {k: v == "declined" for k, v in read.items() if v != "unsure"}),
                      "unsure_as_declined": agreement({k: fn(ans["BA"][k]) for k in read}, {k: v in ("declined", "unsure") for k, v in read.items()})} for n, fn in defs.items()},
        "disagreements_of_the_primary_list": {"/".join(k): [read[k], cat["BA"][k]] for k in read if hit(ans["BA"][k], PRIMARY) != (read[k] == "declined") and read[k] != "unsure"}}
    # added after the first run, descriptive: how often resampled conversations meet both numeric conditions
    import numpy as np
    rng, byconv = np.random.default_rng(0), collections.defaultdict(list)
    for k in ans["BA"]:
        byconv[k[0], conv(*k)].append(k)
    groups, res["stability"] = list(byconv.values()), {}
    draws = [[k for j in rng.integers(0, len(groups), len(groups)) for k in groups[j]] for _ in range(2000)]
    for n, fn in defs.items():
        f = {k: fn(t) for k, t in ans["BA"].items()}; d, ok = [], 0
        for ks in draws:
            m = {s: float(np.mean([f[k] for k in ks if strat[k] == s])) for s in ("all", "none")}
            d.append(m["none"] - m["all"]); ok += numeric(m)["both"]
        res["stability"][n] = {"no_gold_minus_all_gold": round(float(sum(f[k] for k in ST["none"]) / len(ST["none"]) - sum(f[k] for k in ST["all"]) / len(ST["all"])), 4),
                               "ci95": [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])], "share_of_resamples_meeting_both": round(ok / len(draws), 3)}
    # original, amended, and amended with passive remarks also treated as abstention (exploratory; rule version 1 is unchanged)
    unsup = {}
    for d in ("metrics_vs_gold", "metrics"):
        for c, s in SYS.items():
            for k, r in load(f"{o}/{d}/{s}.metrics.jsonl").items():
                ss = [x for x in SENT.split(ans[c][k].strip()) if len(x.split()) >= 3]; assert len(ss) == len(r["supported"])
                for n, drop in (("original", lambda x: False), ("amended", lambda x: AB.kind(x) == "abstention"), ("amended_any_remark", lambda x: AB.kind(x) == "abstention" or hit(x, "any_remark"))):
                    kept = [ok for x, ok in zip(ss, r["supported"]) if not drop(x)]
                    if kept:
                        unsup.setdefault((d, n, c), {})[k] = 1 - sum(kept) / len(kept)
    res["unsupported_rate"] = {}
    for (d, n, c) in [x for x in unsup if x[2] == "B"]:
        b, x = unsup[d, n, "B"], unsup[d, n, "BA"]
        for s, ks in ST.items():
            q = [k for k in ks if k in b and k in x]; one = lambda v: {("pilot", "/".join(k)): v[k] for k in q}
            t = paired_test(one(x), one(b), cluster_of=conv, macro="topic", n=2000)
            res["unsupported_rate"][f"{d} | {n} | {s}"] = {"n": len(q), "B": round(sum(b[k] for k in q) / len(q), 4), "BA": round(sum(x[k] for k in q) / len(q), 4), "BA-B": round(t["delta"], 4), "ci95": [round(y, 4) for y in t["ci95"]]}
    res["per_turn_BA"] = {"/".join(k): {"stratum": strat[k], "category": cat["BA"][k], "ai_reading": read[k]} for k in sorted(cat["BA"])}
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_turn_BA",)}, indent=1))


if __name__ == "__main__":
    main()
