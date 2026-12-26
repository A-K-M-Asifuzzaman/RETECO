"""scripts/p2c_stage1_analyze.py on made-up outputs with known effects. No real Stage 1 output is read (none exists), and the
real Phase 2B scores are not used either: only the registered turn ids and strata. CPU, under a minute."""
import collections, contextlib, json, os, random, shutil, sys, tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts"]
import p2c_stage1_analyze as S  # noqa: E402
from p2c_build import CONDITIONS, JUDGES, generators  # noqa: E402

T = S.registered(); K = sorted(T); COMMIT = "a" * 40; model, rev = generators()[S.WINNER][:2]
assert len(K) == 1669 and collections.Counter(v["stratum"] for v in T.values()) == {"none": 413, "partial": 441, "all": 815}


QUIT = "I do not have enough information here."


def put(p, x, lines=False):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f: f.write("".join(json.dumps(r) + "\n" for r in x) if lines else json.dumps(x))


def scores(p, j, name, keys, lower=lambda k, d, u: 0, invalid=()):
    """Everything scores 4, minus `lower`; u is a fixed random number per turn."""
    r = random.Random(7); rows = []
    for k in K:
        u = r.random()
        if k in keys: rows.append({"domain": k[0], "turn_id": k[1], "score": {d: None if (k, d) in invalid else 4 - lower(k, d, u) for d in S.DIMS}, "expected": {}, "p_digits": {}})
    put(f"{p}/{name}.scores.jsonl", rows, True); m, v, e = JUDGES[j]; put(f"{p}/{name}.meta.json", {"judge": m, "judge_revision": v, "engine": json.loads(e)})


def metrics(p, name, bad, own=lambda k: None):
    """Two sentences per answer; the second one is unsupported on a share bad(turn) of the turns."""
    r = random.Random(11); rows = []
    for k in K:
        ok = r.random() >= bad(k); rows.append({"domain": k[0], "turn_id": k[1], "nli_support": 1.0 if ok else 0.5, "nli_contradicted": 0.0, "words": 20, "supported": [True, ok], "contradicted": [False, False]})
        if own(k):  # (answer, flags) given by the case
            f = own(k)[1]; rows[-1] |= {"nli_support": sum(f) / len(f), "supported": f, "contradicted": [False] * len(f)}
    put(f"{p}/{name}.metrics.jsonl", rows, True)


def world(w, ba=lambda j, k, d, u: 0, ba_bad=lambda k: 0.2 if T[k]["stratum"] == "none" else 0.3, invalid=(), drift=0, own=lambda k: None):
    """Sessions: s1 = B, s2 = CL, s3 = BA. B: a point lower than ORACLE in every dimension where no gold was retrieved."""
    for i, c in enumerate(("B", "CL", "BA"), 1):
        o, s = f"{w}/s{i}", S.SYS[c]; put(f"{o}/session_meta.json", {"code_commit": COMMIT})
        put(f"{o}/gen/{s}/meta.json", {"model": model, "model_revision": rev, "variant": CONDITIONS[c][0], "evidence": CONDITIONS[c][1], "split": "train", "folds": [1, 2, 3, 4]})
        quit_ = lambda k: c == "BA" and T[k]["stratum"] == "none"
        put(f"{o}/gen/{s}/answers.jsonl", [{"domain": k[0], "turn_id": k[1], "answer": (c == "BA" and own(k) or ["A plain fact here. " + (QUIT if quit_(k) else "Another plain fact here.")])[0]} for k in K], True)
        bad = {"B": lambda k: 0.5 if T[k]["stratum"] == "none" else 0.3, "CL": lambda k: 0.8, "BA": ba_bad}[c]
        for d in ("metrics", "metrics_vs_gold")[:1 if c == "CL" else 2]: metrics(f"{o}/{d}", s, bad, own if c == "BA" else lambda k: None)
        for j in S.JUDGED:
            base = lambda k, d, u: int(T[k]["stratum"] == "none")
            if c in S.JUDGED[j]:
                scores(f"{o}/{j}", j, s, T, (lambda k, d, u, j=j: base(k, d, u) + ba(j, k, d, u)) if c == "BA" else base, invalid if c == "BA" and j == "J2" else ())
            if c != "CL": scores(f"{o}/{j}_drift", j, S.DRIFT, set(S.drift_keys(T)), lambda k, d, u: int(u < drift))
    for j in JUDGES: scores(f"{w}/oracle/{j}", j, S.ORACLE, T)
    metrics(f"{w}/oracle/m", S.ORACLE, lambda k: 0.2); return w


def go(w, *more, n=200, sessions=(1, 2, 3)):
    with contextlib.redirect_stdout(None):
        return S.main(["--out_dirs", *[f"{w}/s{i}" for i in sessions], "--commit", COMMIT, "--oracle_judge", f"{w}/oracle", "--oracle_metrics", f"{w}/oracle/m",
                       "--out", f"{w}/r.json", "--n", str(n), "--workers", "1", *more])


def rule(r): return r["BA_rule"]["decision"], [v["result"] for v in r["BA_rule"]["conditions"].values()]


FEW = {(K[0], d) for d in S.DIMS}; MANY = {(k, "coherence") for k in K if T[k]["stratum"] == "all"}
PAIR = ("--systems", "B", "BA")  # the rule does not read CL
P, F, I = "PASS", "FAIL", "INCONCLUSIVE"
CASES = {"macro_loss": (dict(ba=lambda j, k, d, u: int(u < 0.2)), [F, F, None, None, P]),  # -0.05: on the 0.05 margin, so either way not a pass
         "wide": (dict(ba=lambda j, k, d, u: int(u < 0.075)), [I, I, P, P, P]),  # -0.019
         "j2_only": (dict(ba=lambda j, k, d, u: int(j == "J2" and u < 0.2)), [P, F, P, P, P]),
         "completeness": (dict(ba=lambda j, k, d, u: int(j == "J1" and d == "completeness" and u < 0.28)), [P, P, F, P, P]),
         "no_gain": (dict(ba_bad=lambda k: 0.5 if T[k]["stratum"] == "none" else 0.0), [P, P, P, P, F]),  # better only where gold was found
         "one_missing": (dict(invalid=FEW), [P] * 5),
         "many_missing": (dict(invalid=MANY), [P, "NOT SETTLED (missing values)", P, P, P])}
b, ba = S.SYS["B"], S.SYS["BA"]
no_gold = lambda k: T[k]["stratum"] == "none"; odd = lambda k: K.index(k) % 5 < 2
SENSITIVE, KEPT, BOTH = "PROTOCOL-SENSITIVE", "B is kept", "BA replaces B"
# Amendment 1: (what BA answers, original result of condition 4, amended result, final). B: 25% unsupported without gold.
AMENDED = {"penalized": (lambda k: no_gold(k) and ("A plain fact here. " + QUIT, [True, not odd(k) and K.index(k) % 2 == 0]), F, P, SENSITIVE),  # honest abstention counted as false
           "diluted": (lambda k: no_gold(k) and ("A plain fact here. " + QUIT, [not odd(k), True]), P, F, SENSITIVE),  # abstention counted as true, 40% of the facts are not
           "abstains_always": (lambda k: (QUIT, [True]), P, "NOT EVALUABLE", SENSITIVE),
           "abstains_without_gold": (lambda k: no_gold(k) and (QUIT, [False]), F, "NOT EVALUABLE", KEPT),
           "abstains_with_gold": (lambda k: (QUIT, [True]) if T[k]["stratum"] == "all" and odd(k) else no_gold(k) and ("A plain fact here. " + QUIT, [True, True]), P, "FAIL (abstains", SENSITIVE),
           "same_as_B": (lambda k: ("A plain fact here. Another plain fact here.", [True, True]), P, P, BOTH)}


def cut(p): L = open(p).read().splitlines(True); open(p, "w").write("".join(L[:-1]))


def swap(p, x, y): t = open(p).read(); assert x in t; open(p, "w").write(t.replace(x, y))


HARM = {"turn_lost": lambda w: cut(f"{w}/s1/J1/{b}.scores.jsonl"), "answer_lost": lambda w: cut(f"{w}/s3/gen/{ba}/answers.jsonl"),
        "other_judge": lambda w: swap(f"{w}/s1/J2/{b}.meta.json", "fb3313d2", "deadbeef"), "other_weights": lambda w: swap(f"{w}/s3/gen/{ba}/meta.json", "a7042144", "deadbeef"),
        "other_prompt": lambda w: swap(f"{w}/s3/gen/{ba}/meta.json", '"P2"', '"P1"'), "other_commit": lambda w: swap(f"{w}/s2/session_meta.json", "a" * 40, "b" * 40),
        "twice": lambda w: shutil.copytree(f"{w}/s1/J1", f"{w}/s2/J1", dirs_exist_ok=True), "no_file": lambda w: os.remove(f"{w}/s3/metrics_vs_gold/{ba}.metrics.jsonl")}


def effects(W):
    """Known effects: B is 0.25 below ORACLE without gold and equal with it; the overall value is recomputed without project code."""
    put(f"{W}/ph.json", ["enough information"]); r = go(world(W), "--phrases", f"{W}/ph.json")
    assert not r["problems"] and r["drift"]["within_limits"] and rule(r) == ("BA replaces B", [P] * 5), rule(r)
    e = r["comparisons"]["B - ORACLE"]; g = e["J1 macro"]["gold_coverage"]
    assert abs(g["none"]["delta"] + 0.25) < 1e-9 and g["all"]["delta"] == 0 == g["partial"]["delta"]
    dom = collections.defaultdict(list)
    for k in K: dom[k[0]].append(-0.25 * (T[k]["stratum"] == "none"))
    assert abs(e["J1 macro"]["overall"]["all turns"]["delta"] - np.mean([np.mean(v) for v in dom.values()])) < 1e-9
    assert sum(x["n"] for x in e["J2 faithfulness"]["domain"].values()) == sum(x["n"] for x in e["J2 faithfulness"]["depth"].values()) == 1669
    c = r["comparisons"]["BA - B"]; assert c["abstention rate"]["gold_coverage"]["none"]["delta"] == 1 and c["abstention rate"]["gold_coverage"]["all"]["delta"] == 0
    assert c["aware unsupported_claims"]["gold_coverage"]["none"]["a"] == 0 < c["vs_gold unsupported"]["gold_coverage"]["none"]["a"]
    assert r["BA_rule"]["final"] == r["BA_rule"]["amended"]["decision"] == "BA replaces B"
    a = r["abstention_aware"]; n = a["counts"]["BA"]["none"]; assert (n["turns"], n["claims"], n["abstention_sentences"], n["answers_mixed"]) == (413, 413, 413, 413)
    assert set(a["per_system"]) == {"B", "CL", "BA"} and a["per_system"]["CL"]["answered"]["overall"]["all turns"]["mean"] == 1 and a["sentences_to_read"] == {"abstention": [QUIT], "mixed": []}


def one_rule(W, n):
    """Each condition of the rule can stop BA on its own."""
    kw, want = CASES[n]; r = go(world(W, **kw), *PAIR, n=100, sessions=(1, 3)); decision, got = rule(r)
    assert decision == ("BA replaces B" if want == [P] * 5 else "B is kept") and all(w in (None, g) for w, g in zip(want, got)), (n, got)
    if n == "one_missing": assert r["BA_rule"]["conditions"]["J2 macro, margin 0.02"]["pairs_missing"] == 1


def amended(W, n):
    """Original and amended verdicts side by side; a disagreement never replaces B."""
    own, first, second, final = AMENDED[n]; r = go(world(W, own=own), *PAIR, n=100, sessions=(1, 3))["BA_rule"]; got = list(r["conditions"].values())[-1]["result"], r["amended"]["hallucination_condition"]
    assert got[0] == first and got[1]["result"].startswith(second) and r["final"].startswith(final), (n, got, r["final"])
    assert (r["final"] == BOTH) == (r["decision"] == r["amended"]["decision"] == BOTH)
    if n == "abstains_always": assert got[1]["evaluable_pairs"] == 0 and "defined_pairs" not in got[1]


def drift_blocks(W):
    """Drift blocks the judge comparison with ORACLE, and only that, until ORACLE is re-judged."""
    r = go(world(W, drift=0.3)); assert not r["drift"]["within_limits"] and "J1 macro" not in r["comparisons"]["B - ORACLE"] and "vs_gold unsupported" in r["comparisons"]["B - ORACLE"]
    assert "J1 macro" in go(W, "--systems", "B", "--oracle_rejudge", f"{W}/oracle", sessions=(1,))["comparisons"]["B - ORACLE"]


def damage(W):
    """Damaged or mixed-up outputs give no results at all."""
    world(f"{W}/ok")
    for n, h in HARM.items():
        w = f"{W}/{n}"; shutil.copytree(f"{W}/ok", w); h(w); r = go(w); assert r["problems"] and "BA_rule" not in r, n; shutil.rmtree(w)


def b_alone(W):
    """B alone is enough for a report; retrieval has gold at rank 1 for every registered turn."""
    q = collections.defaultdict(list)
    for x, t in K: q[x].append(t)
    for x, ts in q.items():
        os.makedirs(f"{W}/data/track2_recor/{x}"); os.makedirs(f"{W}/runs/{x}")
        open(f"{W}/data/track2_recor/{x}/qrels_train.txt", "w").write("".join(f"{t} 0 g 1\n" for t in ts))
        open(f"{W}/runs/{x}/r.trec", "w").write("".join(f"{t} Q0 {doc} {i} {9 - i} x\n" for t in ts for i, doc in enumerate(("g", "n"), 1)))
    r = go(world(W), "--systems", "B", "--data", f"{W}/data", "--runs", W + "/runs/{domain}/r.trec", sessions=(1,))
    assert not r["problems"] and r["BA_rule"].startswith("BA was not run") and list(r["comparisons"]) == ["B - ORACLE"]
    r = r["retrieval_A"]; assert all(r[m]["domain_macro"] == 1 for m in ("nDCG@10", "R@5", "MRR")) and len(r["MRR"]["by_domain"]) == 11


def job(name):
    with tempfile.TemporaryDirectory() as W: one_rule(W, name) if name in CASES else amended(W, name) if name in AMENDED else globals()[name](W)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: list(ex.map(job, ["effects", "drift_blocks", "damage", "b_alone", *CASES, *AMENDED]))
    print(f"test_p2c_stage1_analyze: ok; known effects recovered, {len(CASES)} variants of the BA rule, {len(AMENDED)} of the amended condition, drift block, {len(HARM)} kinds of damage refused, B alone, retrieval")
