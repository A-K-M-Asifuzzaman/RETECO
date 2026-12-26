"""Phase 2B selection with three missing J2 scores: all 125 completions (PREREGISTRATION.md amendment A5).
The frozen selector (p2b_select.py) supplies the gate, the Holm step and the decision function; none of them is changed.
J1 is complete, so its tests are run once. For each completion the J2 domain macros are recomputed as exact fractions, so
a J2 difference of zero is zero and counts as "J2 disagrees in direction", as in the frozen rule.
Judge files are only read. J2 confidence intervals are given at the two extreme completions of each pair, and for the
observed 1,668 turns (labelled; not used for the decision).
usage: p2b_select_sensitivity.py --judge_dir DIR --gen_dir DIR --design_dir DIR --out file.json"""
import argparse, collections, itertools, json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

from p2b_select import DIMS, FINALISTS, N_TURNS, check, conv, decide, domain_macro, holm_p, load, paired_test

KEY, DIM = ("earth_science", "78_turn_1"), "completeness"  # the only missing values this amendment covers
VALUES = range(1, 6)


def exact_macro(rows):
    """rows: {(domain, turn): {dim: 1..5}} -> exact domain macro of the normalized five-dimension mean."""
    by = collections.defaultdict(list)
    for (d, _), s in rows.items():
        by[d].append(sum(s[x] - 1 for x in DIMS))
    return sum(Fraction(sum(v), 20 * len(v)) for v in by.values()) / len(by)


def turn_macro(rows):
    return {k: sum((s[x] - 1) / 4 for x in DIMS) / len(DIMS) for k, s in rows.items()}


def fill(rows, v):
    return {**rows, KEY: {**rows[KEY], DIM: v}}


def main():
    ap = argparse.ArgumentParser()
    for x in ("judge_dir", "gen_dir", "design_dir", "out"): ap.add_argument(f"--{x}", required=True)
    a = ap.parse_args(); S = list(FINALISTS)
    problems, info = check(a)
    # accept the approved three missing values and nothing else
    other = [p for p in problems if not (p.startswith("J2 ") and "valid five-dimension macro" in p)]
    raw = {} if other else {(j, s): {k: r["score"] for k, r in load(f"{a.judge_dir}/{j}/{s}.scores.jsonl").items()} for j in ("J1", "J2") for s in S}
    ok = lambda x: type(x) is int and 1 <= x <= 5
    bad = {(j, s, k, d) for (j, s), rows in raw.items() for k, sc in rows.items() for d in DIMS if not ok(sc.get(d))}
    if other or bad != {("J2", s, KEY, DIM) for s in S}:
        res = {"status": "NOT APPLICABLE: defects differ from the three approved missing values", "selected": None,
               "problems": problems, "missing": sorted(map(str, bad))}
        json.dump(res, open(a.out, "w"), indent=1); print(res["status"], *problems, sep="\n  "); return
    j1t = {s: turn_macro(raw["J1", s]) for s in S}; j1 = {s: domain_macro(j1t[s]) for s in S}
    pairs = list(itertools.combinations(sorted(S, key=j1.get, reverse=True), 2))  # (higher, lower) on J1
    obs = {s: {k: v for k, v in raw["J2", s].items() if k != KEY} for s in S}
    jobs = {("J1", "observed, complete", *p): (j1t[p[0]], j1t[p[1]]) for p in pairs}
    for x, y in pairs:
        jobs["J2", f"observed {N_TURNS - 1} turns", x, y] = (turn_macro(obs[x]), turn_macro(obs[y]))
        for name, vx, vy in (("lowest completion", 1, 5), ("highest completion", 5, 1)):
            jobs["J2", name, x, y] = (turn_macro(fill(raw["J2", x], vx)), turn_macro(fill(raw["J2", y], vy)))
    with ProcessPoolExecutor(4) as ex:
        t = dict(zip(jobs, ex.map(paired_test, *zip(*jobs.values()), [conv] * len(jobs), ["domain"] * len(jobs))))
    p1 = {p: t[("J1", "observed, complete", *p)]["p_randomization"] for p in pairs}; adj = holm_p(p1)
    m2 = {s: {v: exact_macro(fill(raw["J2", s], v)) for v in VALUES} for s in S}
    g = {s: json.load(open(f"{a.gen_dir}/{s}/meta.json")) for s in S}; sec = {s: g[s]["gen_s"] / g[s]["n_turns"] for s in S}
    rows, adj2 = [], holm_p({p: p1[p] for p in pairs[:2]})
    for vs in itertools.product(VALUES, repeat=3):
        v = dict(zip(S, vs)); d2 = {(x, y): m2[x][v[x]] - m2[y][v[y]] for x, y in pairs}
        r = decide(j1, adj, d2, sec, FINALISTS)
        rows.append({"assignment": v, "j2_delta": {f"{x} - {y}": float(d) for (x, y), d in d2.items()},
                     "j2_signs": {f"{x} - {y}": (d > 0) - (d < 0) for (x, y), d in d2.items()}, **r,
                     "selected_if_holm_leader_pairs_only": decide(j1, adj2, d2, sec, FINALISTS)["selected"]})
    assert len(rows) == 125
    count = {s: sum(r["selected"] == s for r in rows) for s in S}; stable = max(count.values()) == 125
    n_dom = collections.Counter(d for d, _ in raw["J2", S[0]]); one = Fraction(1, 5 * n_dom[KEY[0]] * len(n_dom))
    pick = max(count, key=count.get) if stable else None
    res = {"status": "SENSITIVITY-STABLE: all 125 completions select the same model; three J2 values remain unresolved" if stable
           else "UNRESOLVED: the selection depends on the missing values", "selected": pick,
           "selected_model": {"model": g[pick]["model"], "revision": g[pick]["model_revision"]} if stable else None,
           "assignments_selecting": count, "by_tie_break_in": sum(r["by_tie_break"] for r in rows),
           "assignments_selecting_if_holm_leader_pairs_only": {s: sum(r["selected_if_holm_leader_pairs_only"] == s for r in rows) for s in S},
           "tie_reasons": sorted({f"{m}: {', '.join(w)}" for r in rows for m, w in r["tied_with_leader"].items()}),
           "impact_bound": {"turns_in_domain": n_dom[KEY[0]], "domains": len(n_dom), "one_model_mean_max_change": float(one), "pair_difference_max_range": float(2 * one), "formula": "(1/5) / (turns in domain x domains)"},
           "J1_macro_observed": j1, "J2_macro_observed_1668_turns": {s: domain_macro(turn_macro(obs[s])) for s in S},
           "J2_macro_hypothetical_range": {s: [float(m2[s][1]), float(m2[s][5])] for s in S},
           "pairs": {f"{j} [{n}] {x} - {y}": {**r, **({"p_holm3": adj[x, y]} if j == "J1" else {})} for (j, n, x, y), r in t.items()},
           "efficiency": {s: {"session_s_per_turn": sec[s], "params_b": FINALISTS[s], "revision": g[s]["model_revision"]} for s in S},
           "completeness": info, "assignments": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("status", "selected", "assignments_selecting", "by_tie_break_in", "tie_reasons")}, indent=1))


if __name__ == "__main__":
    main()
