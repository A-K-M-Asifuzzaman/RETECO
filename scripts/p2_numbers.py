"""Write every generation score (Phases 2B and 2C) used by the paper as LaTeX macros, each traced to its results file.
usage: p2_numbers.py > instructor_handoff/RETECO/paper/numbers_gen.tex"""
import json, os
from decimal import ROUND_HALF_UP, Decimal

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
J = lambda p: json.load(open(f"{ROOT}/{p}"))
out = []
q = lambda v, n=3: str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP)).replace("-0.000", "0.000")
s = lambda v, n=3: (x if (x := q(v, n)).startswith("-") else "+" + x)
ci = lambda d, c, n=3: f"{s(d, n)} [{s(c[0], n)}, {s(c[1], n)}]"
pc = lambda v: q(100 * v, 1)


def m(name, value, src):
    assert name.isalpha(), name
    out.append(f"\\newcommand{{\\{name}}}{{{value}}}  % {src}")


# 2b: selection on folds 1-4
f = "results/phase2b/analysis/select_S_sensitivity.json"; S = J(f); f2 = "results/phase2b/analysis/select_S_evidence.json"; E = J(f2)
f3 = "results/phase2b/analysis/select_S_metrics_summary.json"; M = J(f3)
G = {"G": "S_granite42_8b_P1", "QN": "S_qwen35_9b_P1", "QF": "S_qwen35_4b_P1"}
for t, k in G.items():
    m(f"genJone{t}", q(S["J1_macro_observed"][k]), f); m(f"genJtwo{t}", q(S["J2_macro_observed_1668_turns"][k]), f)
    m(f"genNli{t}", q(M[k]["nli_support"]["domain_macro"]), f3); m(f"genWords{t}", q(M[k]["words"]["turn_mean"], 0), f3); m(f"genBert{t}", q(M[k]["bertscore"]["domain_macro"]), f3)
m("genNliREF", q(M["REF"]["nli_support"]["domain_macro"]), f3); m("genWordsREF", q(M["REF"]["words"]["turn_mean"], 0), f3)
for t in ("QN", "QF"):
    x = S["pairs"][f"J1 [observed, complete] {G['G']} - {G[t]}"]; m(f"genDJone{t}", ci(x["delta"], x["ci95"]), f)
    x = S["pairs"][f"J2 [lowest completion] {G['G']} - {G[t]}"]; m(f"genDJtwo{t}", ci(x["delta"], x["ci95"]), f + " (completion least favourable to Granite)")
for j, t in (("J1", "one"), ("J2", "two")):
    x = E["granite_minus"][f"{j} | faithfulness | {G['QN']} | all"]; m(f"genFaithJ{t}", ci(x["delta"], x["ci95"]), f2)
m("genAssign", S["assignments_selecting"][G["G"]], f)
V = J("results/phase2b/analysis/validate_D.json")
acc = lambda j, only: [d["pairwise_acc"] for p, x in V[j].items() if p != "REF_mean" and (p == "FACTERR") == only for d in x.values() if d["targeted"]]
for j, t in (("J1", "one"), ("J2", "two")):
    m(f"valFactJ{t}", f"{q(min(acc(j, True)), 2)}--{q(max(acc(j, True)), 2)}", "results/phase2b/analysis/validate_D.json"); m(f"valOtherJ{t}", q(min(acc(j, False)), 2), "results/phase2b/analysis/validate_D.json, lowest of the other targeted cells")

# 2c: pilot
f = "results/phase2c/pilot_run/report.json"; R = J(f)["tables"]; f2 = "results/phase2c/exploratory.json"; X = J(f2); f3 = "results/phase2c/g4/assessment.json"; A = J(f3)
orig, new = R["groundedness"]["against the gold passages (hallucination measure)"], R["abstention_aware (Amendment 1)"]["against the gold passages"]
own = R["abstention_aware (Amendment 1)"]["against the retrieved top 5"]
ST = (("All", "all"), ("Part", "partial"), ("None", "none"), ("Tot", "overall"))
for t, st in ST:
    e = X["error_propagation"]; x = e[f"B - ORACLE | unsupported_vs_gold | {st}"]
    m(f"uO{t}", q(x["oracle"]), f2); m(f"uB{t}", q(x["system"]), f2); m(f"uBO{t}", ci(x["difference"], x["ci95"]), f2)
    y = orig[f"unsupported_rate | {st}"]; assert abs(y["B"] - x["system"]) < 1e-3; m(f"uBA{t}", q(y["BA"]), f); m(f"dOrig{t}", ci(y["BA-B"], y["ci95"]), f)
    y = new[f"unsupported_claims | {st}"]; m(f"aB{t}", q(y["B"]), f); m(f"aBA{t}", q(y["BA"]), f); m(f"dAmend{t}", ci(y["BA-B"], y["ci95"]), f)
    y = own[f"unsupported_claims | {st}"]; m(f"oB{t}", q(y["B"]), f); m(f"oBA{t}", q(y["BA"]), f); m(f"dOwn{t}", ci(y["BA-B"], y["ci95"]), f)
    y = own[f"contradicted_claims | {st}"]; m(f"dCon{t}", ci(y["BA-B"], y["ci95"]), f)
    y = new[f"says_missing | {st}"]; m(f"missB{t}", pc(y["B"]), f); m(f"missBA{t}", pc(y["BA"]), f)
    if st != "overall":
        y = A["unsupported_rate"][f"metrics_vs_gold | amended_any_remark | {st}"]; m(f"dAny{t}", ci(y["BA-B"], y["ci95"]), f3)
for j, t in (("J1", "one"), ("J2", "two")):
    for d in ("macro", "completeness", "correctness", "faithfulness"):
        x = (R["groundedness"]["J1 faithfulness" if j == "J1" else "J2 faithfulness"] if d == "faithfulness" else R["correctness_completeness"][j])[f"{d} | overall"]
        m(f"p{d[:4]}J{t}B", q(x["B"]), f); m(f"p{d[:4]}J{t}BA", q(x["BA"]), f); m(f"p{d[:4]}J{t}D", ci(x["BA-B"], x["ci95"]), f)
x = X["j1_40_turns"]["B - ORACLE | macro"]; m("jOracle", q(x["oracle"]), f2); m("jBO", ci(x["difference"], x["ci95"]), f2)
x = R["answer_length_words"]["words | overall"]; m("wB", q(x["B"], 0), f); m("wBA", q(x["BA"], 0), f)
for t, n in (("Full", "full_refusal"), ("Strict", "strict"), ("Cannot", "cannot"), ("NoEv", "no_evidence"), ("Any", "any_remark")):
    d = A["definitions"][n]
    for u, st in ST[:3]:
        m(f"g{t}{u}", f"{d['BA'][st]['count']}/{A['turns'][st]}", f3); m(f"g{t}{u}Pc", pc(d["BA"][st]["rate"]), f3)
    m(f"g{t}Both", "yes" if d["numeric_conditions_BA"]["both"] else "no", f3); m(f"g{t}Stable", q(100 * A["stability"][n]["share_of_resamples_meeting_both"], 0), f3)
    y = A["against_the_ai_reading"]["lists"][n]["unsure_left_out"]; m(f"g{t}Err", f"{y['fp']} / {y['fn']}", f3)
x = A["stability"]["strict"]; m("gStrictDiff", ci(x["no_gold_minus_all_gold"], x["ci95"]), f3)
for k, v in A["against_the_ai_reading"]["labels"].items(): m(f"read{k.capitalize()}", v, f3)
c = X["retrieval_top5_folds_1_4"]
for t, x in (("Tot", c["overall_turn_mean"]), ("One", c["by_turn"]["1"]), ("Five", c["by_turn"]["5+"])):
    for st in ("all", "partial", "none"): m(f"cov{t}{st.capitalize()}", pc(x[st]), f2)
rows = [f"{k.replace('_', ' ')} & {x['turns']} & {q(x['nDCG@10'])} & {q(x['R@5'])} & {pc(x['all'])} & {pc(x['partial'])} & {pc(x['none'])} \\\\" for k, x in sorted(c["by_domain"].items(), key=lambda z: z[1]["none"])]
m("covDomainRows", " ".join(rows), f2)
print("% generated by scripts/p2_numbers.py; do not edit by hand")
print("\n".join(o.split("  % ")[0].replace(" -0.", " $-$0.").replace("[-0.", "[$-$0.").replace("{-0.", "{$-$0.") + "  % " + o.split("  % ")[1] for o in out))
