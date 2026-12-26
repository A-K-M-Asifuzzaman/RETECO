"""Phase 2B model selection on S (folds 1-4), exactly as registered (docs/phase2b/PREREGISTRATION.md section 5 + A1.5).
Written and committed before any S judge score was available.

1. Completeness gate: every finalist has all 1,669 turns from both judges, each with a valid 1-5 score on all five
   dimensions, at the judge revisions validated on D and with the same turns as its answers file. One missing or invalid
   score is enough: the script reports it and selects nothing. No turn is ever dropped.
2. Leader = highest J1 domain-macro mean. A model is tied with the leader if the leader's J1 lead has Holm-corrected
   p >= 0.05, or if J2's difference does not have the same sign. No tie -> leader. Tie -> among the leader and its tied
   models: fewer GPU-seconds per turn (measured generation time on S), then fewer parameters.
Fixed here because the registration leaves it open: the Holm family is all three finalist pairs (the leader is chosen
from the data); the two leader pairs alone are reported as a sensitivity check. The registration does not say how to treat
invalid judge outputs, so the strictest reading is used (gate 1).
Implementation fixes after the research lead's pre-result audit, still before any S judge score was read (rule, thresholds
and Holm scope unchanged): (a) means are compared at full precision and rounded only for display - before, the leader was
taken from 4-decimal means; (b) gate 1 checks valid five-dimension scores - before, turns with an invalid score passed the
gate and were dropped pairwise. Regression tests: tests/test_p2b_select.py.
usage: p2b_select.py --judge_dir DIR(with J1/, J2/) --gen_dir DIR --design_dir DIR --out file.json | --self_test"""
import argparse, collections, glob, itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src"); sys.path.insert(0, HERE)
from p2b_analyze import DIMS, conv, load, means, per_turn  # noqa: E402
from reteco.stats import paired_test  # noqa: E402

FINALISTS = {"S_qwen35_9b_P1": 9, "S_granite42_8b_P1": 8, "S_qwen35_4b_P1": 4}  # nominal parameters, billions
N_TURNS = 1669


def holm_p(ps):
    out, prev, m = {}, 0.0, len(ps)
    for i, k in enumerate(sorted(ps, key=ps.get)):
        prev = max(prev, min(1.0, ps[k] * (m - i))); out[k] = prev
    return out


def domain_macro(v):
    """Unrounded domain-macro mean of {(domain, turn): value}; the same statistic as paired_test's delta."""
    by = collections.defaultdict(list)
    for (d, _), x in v.items():
        by[d].append(x)
    return sum(sum(x) / len(x) for x in by.values()) / len(by)


def decide(j1, p_adj, j2_delta, sec, params):
    """j1: {model: mean}; p_adj, j2_delta: keyed by (leader, other)."""
    leader = max(j1, key=j1.get)
    tied = {m: [w for w, c in (("J1 lead not significant", p_adj[leader, m] >= 0.05), ("J2 disagrees in direction", j2_delta[leader, m] <= 0)) if c]
            for m in j1 if m != leader}
    tied = {m: w for m, w in tied.items() if w}
    pick = min([leader, *tied], key=lambda m: (sec[m], params[m])) if tied else leader
    return {"j1_leader": leader, "tied_with_leader": tied, "by_tie_break": bool(tied), "selected": pick}


def check(a):
    problems, info = [], {}
    for j in ("J1", "J2"):
        ref = json.load(open(sorted(glob.glob(f"{a.design_dir}/{j}/*.meta.json"))[0]))
        for s in FINALISTS:
            f = f"{a.judge_dir}/{j}/{s}"
            if not (os.path.exists(f + ".meta.json") and os.path.exists(f + ".scores.jsonl")):
                problems.append(f"{j} {s}: output missing"); continue
            m, sc = json.load(open(f + ".meta.json")), load(f + ".scores.jsonl")
            ans = {(r["domain"], r["turn_id"]) for r in map(json.loads, open(f"{a.gen_dir}/{s}/answers.jsonl"))}
            ok = lambda r, d: type(r["score"].get(d)) is int and 1 <= r["score"][d] <= 5
            bad = {d: sum(not ok(r, d) for r in sc.values()) for d in DIMS}
            lines = sum(1 for _ in open(f + ".scores.jsonl")); valid = sum(all(ok(r, d) for d in DIMS) for r in sc.values())
            info[f"{j} {s}"] = {"records": lines, "n": len(sc), "valid_macro": valid, "required": N_TURNS, "invalid_by_dim": bad, "meta_invalid": m["invalid"], "refit": m["refit_to_context_prompts"], "revision": m["judge_revision"]}
            if len(sc) != N_TURNS or set(sc) != ans:
                problems.append(f"{j} {s}: {len(sc)} turns, {len(ans - set(sc))} missing")
            if lines != len(sc):
                problems.append(f"{j} {s}: {lines - len(sc)} duplicate records")
            if valid != len(sc):
                ex = [f"{k[0]}/{k[1]}" for k, r in sc.items() if not all(ok(r, d) for d in DIMS)][:5]
                problems.append(f"{j} {s}: only {valid} of {N_TURNS} turns have a valid five-dimension macro; invalid by dimension {bad}; e.g. {ex}")
            problems += [f"{j} {s}: {k} {m[k]} != {ref[k]} (design run)" for k in ("judge", "judge_revision", "engine", "decoding", "passage_tokens") if m[k] != ref[k]]
    return problems, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self_test", action="store_true")
    for x in ("judge_dir", "gen_dir", "design_dir", "out"): ap.add_argument(f"--{x}")
    a = ap.parse_args()
    if a.self_test:
        p = {("a", "b"): .01, ("a", "c"): .2}; d = {("a", "b"): .1, ("a", "c"): .1}; q = {"a": 3, "b": 2, "c": 1}; s = {"a": .9, "b": .8, "c": .7}
        assert decide(s, {**p, ("a", "c"): .01}, d, q, q)["selected"] == "a"          # clear leader
        r = decide(s, p, d, q, q); assert r["selected"] == "c" and list(r["tied_with_leader"]) == ["c"]  # c tied and faster; b not tied
        r = decide(s, {**p, ("a", "c"): .01}, {**d, ("a", "b"): -.1}, q, q); assert r["selected"] == "b"  # J2 disagrees on b
        assert decide(s, p, d, {"a": 1, "b": 2, "c": 3}, q)["selected"] == "a"         # leader wins its own tie-break
        h = holm_p({"x": .01, "y": .04, "z": .03}); assert [round(h[k], 3) for k in "xyz"] == [.03, .06, .06]
        print("p2b_select self-test: ok"); return
    problems, info = check(a)
    res = {"completeness": {"problems": problems, "outputs": info}}
    if problems:
        res["selection"] = None; print("INCOMPLETE, no selection:", *problems, sep="\n  ")
    else:
        v = {(j, s): per_turn(True, "macro", s, f"{a.judge_dir}/{j}", None) for j in ("J1", "J2") for s in FINALISTS}
        assert all(len(x) == N_TURNS for x in v.values()), "gate 1 let an incomplete system through"
        res["macro"] = {f"{j} {s}": {**means(x), "domain_macro_full": domain_macro(x)} for (j, s), x in v.items()}
        j1 = {s: domain_macro(v["J1", s]) for s in FINALISTS}  # full precision; means() rounds for display
        order = sorted(FINALISTS, key=j1.get, reverse=True); pairs = list(itertools.combinations(order, 2))
        jobs = {}
        for j, (x, y) in itertools.product(("J1", "J2"), pairs):
            jobs[j, x, y] = (v[j, x], v[j, y], conv, "domain")  # paired_test asserts identical turns
        with ProcessPoolExecutor(3) as ex:
            t = dict(zip(jobs, ex.map(paired_test, *zip(*jobs.values()))))
        adj = {j: holm_p({p: t[(j, *p)]["p_randomization"] for p in pairs}) for j in ("J1", "J2")}
        res["pairs"] = {f"{j} {x} - {y}": {**t[j, x, y], "p_holm3": adj[j][x, y]} for j, x, y in t}
        g = {s: json.load(open(f"{a.gen_dir}/{s}/meta.json")) for s in FINALISTS}
        sec = {s: g[s]["gen_s"] / g[s]["n_turns"] for s in g}; d2 = {p: t[("J2", *p)]["delta"] for p in pairs}
        res["selection"] = decide(j1, adj["J1"], d2, sec, FINALISTS)
        res["sensitivity_holm_leader_pairs"] = decide(j1, holm_p({p: t[("J1", *p)]["p_randomization"] for p in pairs[:2]}), d2, sec, FINALISTS)
        res["efficiency"] = {s: {"session_s_per_turn": round(sec[s], 3), "params_b": FINALISTS[s], "model": g[s]["model"], "revision": g[s]["model_revision"]} for s in g}
        print(json.dumps(res["selection"], indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
