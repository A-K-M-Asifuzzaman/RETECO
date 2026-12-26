"""Check a returned Phase 2C pilot (Granite, B and BA) and tabulate it. Written before any pilot output existed.
1. Artifacts: pinned commit, pinned model and judge revisions, the registered turns, step results, no emergency stop.
2. Gates G1-G3 and G5 of docs/phase2c/EXECUTION_PLAN.md: PASS, FAIL or NOT TESTED. G4 needs the abstention phrase list that
   the research lead fixes after reading the BA answers (--phrases, a JSON list of regular expressions); until then PENDING.
   Anything but PASS on every gate means the pilot is not complete. There is no automatic resume: `rerun_needed` lists what
   a rerun would have to produce, and the plan allows at most one.
3. Tables, reported separately: groundedness and unsupported sentences, turns with no retrieved gold passage, abstention
   against hallucination (original and abstention-aware, AMENDMENT_1_ABSTENTION.md), correctness and completeness, judge
   agreement. They are descriptive: the pilot has 120 generated
   and 40 judged turns, and the rule for adopting BA applies to Stage 1 only.
usage: p2c_pilot_report.py --out_dir RETURNED/out --commit SHA --out report.json [--phrases phrases.json]"""
import argparse, collections, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/.."; sys.path.insert(0, HERE)
import p2b_analyze  # noqa: E402
from p2b_analyze import DIMS, conv, per_turn  # noqa: E402
from p2b_metrics import SENT  # noqa: E402
from reteco import abstention as AB  # noqa: E402
from p2c_build import CONDITIONS, JUDGES, PILOT_CONDITIONS, generators  # noqa: E402
from reteco.stats import paired_test  # noqa: E402

WINNER = "granite42_8b"
SYS = {c: f"PL_{WINNER}_{c}" for c in PILOT_CONDITIONS}
STRATA = ("all", "partial", "none")


BROKEN = collections.Counter()  # file -> unreadable lines (a process killed while writing); those turns count as missing


def parse(s, path):
    try:
        return json.loads(s)
    except ValueError:
        BROKEN[path] += 1


def jload(p):
    return parse(open(p).read(), p) if os.path.exists(p) else None


def load(path):
    BROKEN.pop(path, None)
    rows = [parse(x, path) for x in open(path)] if os.path.exists(path) else []
    return {(r["domain"], r["turn_id"]): r for r in rows if r}


p2b_analyze.load = load  # per_turn reads through it


def keyset(f):
    return {tuple(k.split("/", 1)) for k in json.load(open(f"{ROOT}/results/phase2c/{f}"))}


def check(o, commit):
    want, judged = keyset("pilot_generate.json"), keyset("pilot_judge.json")
    model, rev = generators()[WINNER][:2]
    P = collections.defaultdict(list); tested = collections.defaultdict(lambda: True); info = {}; rerun = []
    m = jload(f"{o}/session_meta.json")
    if os.path.exists(f"{o}/emergency_stop.json"):
        P["G1"].append("the emergency stop fired")
    if m is None:
        P["G1"].append("session_meta.json is missing"); m = jload(f"{o}/emergency_stop.json") or jload(f"{o}/session_progress.json") or {}
    if m.get("code_commit") != commit:
        P["G1"].append(f"ran commit {m.get('code_commit')}, expected {commit}")
    steps = [r["rc"] for r in m.get("step_results", [])]
    info["session"] = {k: m.get(k) for k in ("returncode", "wall_hours", "estimated_charged_gpu_hours", "actual_charged_gpu_hours", "peak_gpu_mem_mib")} | {"step_results": m.get("step_results")}
    if len(steps) != 5 or any(r != 0 for r in steps[:3]):
        P["G1"].append(f"generation or a judge did not finish: step results {steps}")
    if jload(f"{o}/gen/failed_models.json") != []:
        P["G1"].append("failed_models.json is missing or not empty")
    for c, s in SYS.items():
        g = jload(f"{o}/gen/{s}/meta.json"); ans = load(f"{o}/gen/{s}/answers.jsonl")
        if g is None or set(ans) != want:
            P["G1"].append(f"{s}: {len(set(ans) & want)} of {len(want)} registered answers"); tested["G2"] = tested["G4"] = tested["G5"] = False
            rerun.append(f"generate {s}"); continue
        exp = {"model": model, "model_revision": rev, "variant": CONDITIONS[c][0], "evidence": CONDITIONS[c][1], "split": "train", "folds": [0]}
        P["G1"] += [f"{s}: {k} is {g.get(k)!r}, expected {v!r}" for k, v in exp.items() if g.get(k) != v]
        if g["refit_to_context"] > 0.01 * len(want):
            P["G2"].append(f"{s}: {g['refit_to_context']} prompts shortened to fit the context")
        info[s] = {k: g[k] for k in ("n_turns", "refit_to_context", "empty", "hit_max_tokens", "out_tokens_mean", "load_s", "gen_s")}
    for j, (jm, jr, je) in JUDGES.items():
        for s in SYS.values():
            sc, jmeta = load(f"{o}/{j}/{s}.scores.jsonl"), jload(f"{o}/{j}/{s}.meta.json")
            if jmeta is None or set(sc) != judged:
                tested["G3"] = tested["G5"] = False; rerun.append(f"{j} on {s}"); info[f"{j} {s}"] = f"{len(set(sc) & judged)} of {len(judged)} turns"; continue
            if (jmeta["judge"], jmeta["judge_revision"], jmeta["engine"]) != (jm, jr, json.loads(je)):
                P["G3"].append(f"{j} {s}: judge or settings differ from the pinned ones")
            bad = [f"{k[0]}/{k[1]} {d}" for k, r in sc.items() for d in DIMS if r["score"].get(d) not in (1, 2, 3, 4, 5)]
            info[f"{j} {s}"] = {"turns": len(sc), "invalid_scores": len(bad), "of": len(sc) * len(DIMS), "which": bad, "batch_wall_s": jmeta["batch_wall_s"], "batch_prompts": jmeta["batch_prompts"]}
            if len(bad) > 0.01 * len(sc) * len(DIMS):
                P["G3"].append(f"{j} {s}: {len(bad)} invalid scores, above 1%")
    for d in ("metrics", "metrics_vs_gold"):
        for s in SYS.values():
            if set(load(f"{o}/{d}/{s}.metrics.jsonl")) != want:
                rerun.append(f"{d} on {s}")
    if tested["G5"]:  # wall hours per planned Stage 1 session at the pilot's own speed (1,669 turns; CL at B's speed)
        g = [info[s] for s in SYS.values()]; N = 1669; rate = max(x["gen_s"] / x["n_turns"] for x in g)
        jp = {j: info[f"{j} {SYS['B']}"]["batch_wall_s"] / info[f"{j} {SYS['B']}"]["batch_prompts"] for j in JUDGES}
        wall = [r["wall_s"] for r in m["step_results"]]
        proj = {"gen": (g[0]["load_s"] + 3 * N * rate) / 3600, "j1": (wall[1] + (3 * N * 5 + 500) * jp["J1"]) / 3600}
        if steps[3:] == [0, 0]:
            proj["eval"] = (wall[2] + (2 * N * 5 + 500) * jp["J2"] + (wall[3] * 2 + wall[4] * 3) / 240 * N) / 3600
        else:
            tested["G5"] = False
        info["stage1_projection_h"] = {k: round(v, 2) for k, v in proj.items()}
        P["G5"] += [f"Stage 1 {k} session projected at {v:.1f} h, above 9 h" for k, v in proj.items() if v > 9]
    gates = {g: "FAIL" if P[g] else "PASS" if tested[g] else "NOT TESTED" for g in ("G1", "G2", "G3", "G5")}
    gates["G4"] = "PENDING (phrase list not fixed yet)" if tested["G4"] else "NOT TESTED"
    return gates, {k: v for k, v in P.items() if v}, info, rerun


def tables(o, phrases):
    strat = {tuple(k.split("/", 1)): v["stratum"] for k, v in jload(f"{ROOT}/results/phase2c/evidence/train_oof_strata.json").items()}
    ans = {c: load(f"{o}/gen/{s}/answers.jsonl") for c, s in SYS.items()}
    Q, aware = {}, {}
    for c, s in SYS.items():
        for j in JUDGES:
            for m in ["macro", *DIMS]:
                Q[j, m, c] = per_turn(True, m, s, f"{o}/{j}", None)
        for d, tag in (("metrics", "vs_own_top5"), ("metrics_vs_gold", "vs_gold")):
            for m in ("nli_support", "nli_contradicted", "words"):
                Q[tag, m, c] = per_turn(False, m, s, None, f"{o}/{d}")
            Q[tag, "unsupported_rate", c] = {k: 1 - v for k, v in Q[tag, "nli_support", c].items()}
            rows_, v = AB.table({k: r["answer"] for k, r in ans[c].items()}, load(f"{o}/{d}/{s}.metrics.jsonl"))
            Q |= {(f"aware_{tag}", m, c): x for m, x in v.items()}
            if tag == "vs_gold":
                aware[c] = rows_
        if phrases:
            Q["abstention", "rate", c] = {k: float(any(re.search(p, r["answer"], re.I) for p in phrases)) for k, r in ans[c].items()}

    def rows(kind, ms):
        out = {}
        for m in ms:
            b, a = Q.get((kind, m, "B"), {}), Q.get((kind, m, "BA"), {})
            for st in ("overall", *STRATA):
                k = [i for i in b if i in a and st in ("overall", strat[i])]
                if k:
                    # small groups hold one conversation per domain, so the bootstrap is by conversation, not within domain
                    one = lambda v: {("pilot", "/".join(i)): v[i] for i in k}
                    r = paired_test(one(a), one(b), cluster_of=conv, macro="topic", n=2000)
                    out[f"{m} | {st}"] = {"n": len(k), "B": round(float(np.mean([b[i] for i in k])), 4), "BA": round(float(np.mean([a[i] for i in k])), 4),
                                          "BA-B": round(r["delta"], 4), "ci95": [round(x, 4) for x in r["ci95"]]}
                    if kind.startswith("aware"):  # defined values and interval of each system on its own (Amendment 1)
                        for c, v in (("B", b), ("BA", a)):
                            v = {("pilot", "/".join(i)): x for i, x in v.items() if st in ("overall", strat[i])}
                            t = paired_test(v, dict.fromkeys(v, 0.0), cluster_of=conv, macro="topic", n=2000)
                            out[f"{m} | {st}"][f"{c}_alone"] = {"n_defined": len(v), "mean": round(t["delta"], 4), "ci95": [round(x, 4) for x in t["ci95"]]}
        return out or "no data"

    agree = {}
    for c in SYS:
        k = [i for i in Q["J1", "macro", c] if i in Q["J2", "macro", c]]
        agree[c] = {"n": len(k), "mean_J1_minus_J2": round(float(np.mean([Q["J1", "macro", c][i] - Q["J2", "macro", c][i] for i in k])), 4) if k else None,
                    "largest_disagreements": sorted(((round(Q["J1", "macro", c][i] - Q["J2", "macro", c][i], 2), "/".join(i)) for i in k), key=lambda x: -abs(x[0]))[:5]}
    k = [i for i in Q["J1", "macro", "B"] if all(i in Q[j, "macro", c] for j in JUDGES for c in SYS)]
    d = [[Q[j, "macro", "BA"][i] - Q[j, "macro", "B"][i] for i in k] for j in JUDGES]
    nz = [(x, y) for x, y in zip(*d) if abs(x) > 1e-9 and abs(y) > 1e-9]
    agree["BA_vs_B"] = {"turns": len(k), "both_judges_see_a_difference": len(nz), "same_direction": sum((x > 0) == (y > 0) for x, y in nz)}
    claims = {}
    for c, s in SYS.items():
        for k_, r in load(f"{o}/metrics_vs_gold/{s}.metrics.jsonl").items():
            if k_ not in ans[c]:
                continue  # reported as a missing answer by check()
            sents = [x for x in SENT.split(ans[c][k_]["answer"].strip()) if len(x.split()) >= 3]
            u = [x for x, ok in zip(sents, r["supported"]) if not ok]
            if u:
                claims.setdefault("/".join(k_), {"stratum": strat[k_]})[c] = u
    orig, new = rows("vs_gold", ["unsupported_rate"]), rows("aware_vs_gold", [*AB.PER_ANSWER, *AB.PER_TURN])
    d = [t.get(f"{m} | none", {}).get("BA-B") if isinstance(t, dict) else None for t, m in ((orig, "unsupported_rate"), (new, "unsupported_claims"))]
    both = {"original_BA_minus_B": d[0], "amended_BA_minus_B": d[1], "reading": "not available" if None in d else "same direction" if (d[0] < 0) == (d[1] < 0) else "PROTOCOL-SENSITIVE: the two definitions disagree"}
    return {"abstention_aware (Amendment 1)": {"rule_version": AB.VERSION, "against the gold passages": new, "against the retrieved top 5": rows("aware_vs_own_top5", AB.PER_ANSWER),
                                               "counts": {c: AB.totals(x, strat.get) for c, x in aware.items()}, "no_gold_turns_under_both_definitions": both, "sentences_to_read": AB.to_read(aware)},
            "groundedness": {"against the retrieved top 5": rows("vs_own_top5", ["unsupported_rate", "nli_contradicted"]),
                             "against the gold passages (hallucination measure)": rows("vs_gold", ["unsupported_rate", "nli_contradicted"]),
                             "J1 faithfulness": rows("J1", ["faithfulness"]), "J2 faithfulness": rows("J2", ["faithfulness"])},
            "abstention": rows("abstention", ["rate"]) if phrases else "PENDING: phrase list not fixed yet",
            "correctness_completeness": {j: rows(j, ["correctness", "completeness", "relevance", "coherence", "macro"]) for j in JUDGES},
            "answer_length_words": rows("vs_own_top5", ["words"]), "judge_agreement": agree,
            "unsupported_sentences_vs_gold": claims,
            "note": "strata: how much of the turn's gold evidence is in the retrieved top 5; 'none' = no gold passage retrieved"}


def verdict(gates, missing, stopped_early):
    """Fixed 23 Dec 2026, before the pilot ran. FAIL: a gate failed, or G1-G3 were not all tested. PASS: every gate passed and
    nothing is missing. CONDITIONAL PASS: G1-G3 passed and nothing failed, but G4, G5 or a metrics file is still open.
    Only PASS makes Stage 1 eligible for approval; no verdict says anything about BA being better than B."""
    if "FAIL" in gates.values() or any(gates[g] != "PASS" for g in ("G1", "G2", "G3")):
        why = [f"{g}: {v}" for g, v in gates.items() if v != "PASS"]
        return {"decision": "FAIL", "why": why, "incomplete_run": stopped_early}
    open_ = [f"{g}: {v}" for g, v in gates.items() if v != "PASS"] + missing
    return {"decision": "CONDITIONAL PASS" if open_ else "PASS", "why": open_, "incomplete_run": stopped_early}


def main():
    ap = argparse.ArgumentParser()
    for x in ("out_dir", "commit", "out"): ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--phrases"); a = ap.parse_args()
    gates, problems, info, rerun = check(a.out_dir, a.commit)
    phrases = json.load(open(a.phrases)) if a.phrases else None
    t = tables(a.out_dir, phrases)
    if phrases and gates["G4"] != "NOT TESTED":
        r = t["abstention"]; full, none = r["rate | all"]["BA"], r["rate | none"]["BA"]
        gates["G4"] = "PASS" if full <= 0.15 and none > full else "FAIL"
    done = all(v == "PASS" for v in gates.values())
    if BROKEN:
        problems["unreadable_lines"] = {os.path.relpath(k, a.out_dir): v for k, v in BROKEN.items()}; done = False
    res = {"status": "all gates pass" if done else "INCOMPLETE OR FAILED: Stage 1 is blocked", "gates": gates, "problems": problems,
           "rerun_needed": rerun, "decision_on_BA": "none: the adoption rule applies to Stage 1 only", "details": info, "tables": t}
    steps = [r["rc"] for r in (info["session"]["step_results"] or [])]
    early = len(steps) < 5 or any(r != 0 for r in steps) or os.path.exists(f"{a.out_dir}/emergency_stop.json")
    res = {"verdict": verdict(gates, [f"missing: {x}" for x in rerun] + [f"unreadable: {os.path.relpath(k, a.out_dir)}" for k in BROKEN], early)} | res
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("verdict", "status", "gates", "problems", "rerun_needed")}, indent=1))


if __name__ == "__main__":
    main()
