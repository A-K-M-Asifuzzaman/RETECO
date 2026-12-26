"""Stage 1 analysis for Sub-track 2c (docs/phase2c/EXECUTION_PLAN.md sections 4 and 5). Written before any 2C output existed
and tested on made-up outputs only (tests/test_p2c_stage1_analyze.py). CPU, train folds 1-4; dev and test are never read.

1. Check: pinned commit, models, judges and settings; all 1,669 registered turns for every system. Any problem -> no results.
2. Judge drift: the 100 re-judged Phase 2B answers of every judge session against their Phase 2B scores. Mean |difference|
   above 0.02 (macro) or 0.05 (any dimension) blocks the judge comparisons with ORACLE until ORACLE is re-judged.
3. Error propagation (B - ORACLE), hallucination, abstention, answer length, and optionally retrieval (A).
4. The registered BA rule: non-inferiority on J1 and J2 macro (0.02) and J1 completeness and correctness (0.05), and fewer
   unsupported sentences against the gold passages on the no-gold turns (one-sided p < 0.05). Otherwise B is kept.
Where the plan is silent (choices made here, before any output):
- an invalid judge score is never imputed: the pair is left out and counted, and the rule must also hold with every such pair
  set to the worst value for BA. If it holds only without them, the result is NOT SETTLED and B is kept;
- the plan's "non-gold passages at a fixed gold count" cannot vary: every turn has exactly five passages. The breakdown by the
  number of gold passages in the top 5 is reported instead;
- with --phrases, unsupported sentences are also counted without abstention sentences. Descriptive only: the rule uses the
  registered count, in which "I do not have enough information" can itself count as an unsupported sentence.
C2 is not covered; it needs its own approval. Without C2 the Holm family has one member.
usage: p2c_stage1_analyze.py --out_dirs DIR [DIR ...] --commit SHA --oracle_judge DIR(with J1/, J2/) --out file.json
         [--systems B CL BA] [--oracle_rejudge DIR] [--phrases phrases.json]
         [--runs 'DIR/{domain}/run_2a_rerank_fs_oof_train.trec' --data DIR]"""
import argparse, collections, glob, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/.."; sys.path[:0] = [f"{HERE}/../src", HERE]
from p2b_analyze import DIMS, conv, load, means, per_turn  # noqa: E402
from p2b_metrics import SENT  # noqa: E402
from p2c_build import CONDITIONS, JUDGES, generators  # noqa: E402
from reteco.stats import paired_test  # noqa: E402

WINNER = "granite42_8b"
SYS = {c: f"C_{WINNER}_{c}" for c in ("B", "BA", "CL")}
ORACLE, DRIFT = f"S_{WINNER}_P1", f"ORACLE_{WINNER}"
JUDGED = {"J1": ("B", "CL", "BA"), "J2": ("B", "BA")}
MARGIN = {("J1", "macro"): 0.02, ("J2", "macro"): 0.02, ("J1", "completeness"): 0.05, ("J1", "correctness"): 0.05}
DRIFT_MACRO, DRIFT_DIM = 0.02, 0.05
STRATA = ("none", "partial", "all")


def registered():
    """{(domain, turn): evidence stratum record} of the 1,669 turns in folds 1-4."""
    folds = json.load(open(f"{ROOT}/configs/folds_train_v1.json"))["track2_recor"]
    st = {tuple(k.split("/", 1)): v for k, v in json.load(open(f"{ROOT}/results/phase2c/evidence/train_oof_strata.json")).items()}
    return {k: v for k, v in st.items() if folds[k[0]][conv(*k)] != 0}


def drift_keys(turns):
    k = sorted(turns); return k[::len(k) // 100][:100]  # the same turns as p2b_judge.py --limit 100


def depth(tid):
    n = int(tid.rsplit("_turn_", 1)[1]); return "T5+" if n >= 5 else f"T{n}"


class Files:
    """Outputs may come from several sessions; every file must exist exactly once (drift files: once per judge session)."""
    def __init__(self, dirs): self.dirs, self.problems = dirs, []

    def one(self, rel):
        hit = [p for p in (f"{d}/{rel}" for d in self.dirs) if os.path.exists(p)]
        if len(hit) != 1:
            self.problems.append(f"{rel}: {'missing' if not hit else 'found in several sessions'}"); return None
        return hit[0]


def check(a, turns):
    f, P, info = Files(a.out_dirs), [], {}
    model, rev = generators()[WINNER][:2]
    for d in a.out_dirs:
        m = f"{d}/session_meta.json"; c = json.load(open(m)).get("code_commit") if os.path.exists(m) else "no session_meta.json"
        if c != a.commit: P.append(f"{d}: commit {c}, expected {a.commit}")

    def rows(rel, want):
        p = f.one(rel)
        if p:
            r = load(p); lines = sum(1 for _ in open(p))
            if set(r) != set(want) or lines != len(r): P.append(f"{rel}: {len(set(r) & set(want))} of {len(want)} registered turns, {lines} lines")
            return r

    def judge_meta(path, j, name):
        m = json.load(open(path)); jm, jr, je = JUDGES[j]
        if (m["judge"], m["judge_revision"], m["engine"]) != (jm, jr, json.loads(je)): P.append(f"{name}: judge or settings differ from the pinned ones")

    for c in a.systems:
        s = SYS[c]; rows(f"gen/{s}/answers.jsonl", turns); p = f.one(f"gen/{s}/meta.json")
        if p:
            g = json.load(open(p)); exp = {"model": model, "model_revision": rev, "variant": CONDITIONS[c][0], "evidence": CONDITIONS[c][1], "split": "train", "folds": [1, 2, 3, 4]}
            P += [f"{s}: {k} is {g.get(k)!r}, expected {v!r}" for k, v in exp.items() if g.get(k) != v]
            info[s] = {k: g.get(k) for k in ("n_turns", "refit_to_context", "empty", "hit_max_tokens", "out_tokens_mean", "gen_s")}
        for d in ("metrics",) if c == "CL" else ("metrics", "metrics_vs_gold"): rows(f"{d}/{s}.metrics.jsonl", turns)
        for j in JUDGED:
            if c in JUDGED[j]:
                r = rows(f"{j}/{s}.scores.jsonl", turns); p = f.one(f"{j}/{s}.meta.json")
                if p: judge_meta(p, j, f"{j} {s}")
                if r: info[f"{j} {s}"] = {"invalid_scores": sorted(f"{k[0]}/{k[1]} {d}" for k, x in r.items() for d in DIMS if x["score"].get(d) not in (1, 2, 3, 4, 5))}
    for j in JUDGES:
        for base in filter(None, (a.oracle_judge, a.oracle_rejudge)):
            r = load(f"{base}/{j}/{ORACLE}.scores.jsonl")
            if set(r) != set(turns): P.append(f"ORACLE {j} in {base}: {len(set(r) & set(turns))} of {len(turns)} turns")
            else: judge_meta(f"{base}/{j}/{ORACLE}.meta.json", j, f"ORACLE {j}")
    return P + f.problems, info


def drift(a, turns):
    out, ok, want = {}, True, set(drift_keys(turns))
    for j in JUDGES:
        files = [p for d in a.out_dirs for p in glob.glob(f"{d}/{j}_drift/{DRIFT}.scores.jsonl")]
        if not files: out[j] = "NOT CHECKED: no drift output"; ok = False
        for p in files:
            jd, r = os.path.dirname(p), {}
            for m in ("macro", *DIMS):
                x, y = per_turn(True, m, DRIFT, jd, None), per_turn(True, m, ORACLE, f"{a.oracle_judge}/{j}", None); k = want & x.keys() & y.keys()
                r[m] = {"n": len(k), "mean_abs": sum(abs(x[i] - y[i]) for i in k) / max(1, len(k)), "limit": DRIFT_MACRO if m == "macro" else DRIFT_DIM}
            complete = set(load(p)) == want; bad = [m for m, v in r.items() if v["mean_abs"] > v["limit"]]
            out[f"{j} {jd}"] = {"complete": complete, "too_large": bad, "detail": r}; ok &= complete and not bad
    return ok, out


def _test(job):
    name, x, y, n = job
    r = paired_test(x, y, cluster_of=conv, macro="domain", n=n)
    return name, {"n": r["n_topics"], "conversations": r["n_clusters"], "a": means(x)["domain_macro"], "b": means(y)["domain_macro"],
                  **{k: r[k] for k in ("delta", "ci95", "lower95_one_sided", "p_randomization", "p_less")}}


def ba_rule(q, turns, run):
    """q[(source, measure, system)] = {turn: value}. Returns the registered decision; q holds valid values only."""
    none = {k for k, v in turns.items() if v["stratum"] == "none"}
    jobs, gaps = [], {}
    for (src, m), mar in [*MARGIN.items(), (("vs_gold", "unsupported"), None)]:
        x, y = q[src, m, "BA"], q[src, m, "B"]; need = none if mar is None else set(turns); k = need & x.keys() & y.keys(); gaps[src, m] = len(need) - len(k)
        lo, hi = (1.0, 0.0) if mar is None else (0.0, 1.0)  # worst value for BA, best for B
        jobs += [((src, m, "observed"), {i: x[i] for i in k}, {i: y[i] for i in k}),
                 ((src, m, "worst"), {i: x[i] if i in k else lo for i in need}, {i: y[i] if i in k else hi for i in need})]
    t, tests = run(jobs), {}
    for (src, m), mar in [*MARGIN.items(), (("vs_gold", "unsupported"), None)]:
        ok = {w: (t[src, m, w]["delta"] < 0 and t[src, m, w]["p_less"] < 0.05) if mar is None else t[src, m, w]["lower95_one_sided"] > -mar for w in ("observed", "worst")}
        o = t[src, m, "observed"]
        res = "PASS" if all(ok.values()) else "NOT SETTLED (missing values)" if ok["observed"] else "FAIL" if mar is None or o["ci95"][1] < -mar else "INCONCLUSIVE"
        tests[f"{src} {m}" + (" on no-gold turns" if mar is None else f", margin {mar}")] = {"result": res, "pairs_missing": gaps[src, m], **o}
    adopt = all(v["result"] == "PASS" for v in tests.values())
    return {"decision": "BA replaces B" if adopt else "B is kept", "conditions": tests, "holm_family": 1}


def analyze(a, turns, workers):
    f = Files(a.out_dirs); where = lambda rel: os.path.dirname(f.one(rel)); q = {}
    phrases = [re.compile(p, re.I) for p in json.load(open(a.phrases))] if a.phrases else None
    no_answer = lambda s: any(p.search(s) for p in phrases)
    for c in a.systems:
        s = SYS[c]
        for j in JUDGED:
            if c in JUDGED[j]: q |= {(j, m, c): per_turn(True, m, s, where(f"{j}/{s}.scores.jsonl"), None) for m in ("macro", *DIMS)}
        gold = where(f"{'metrics' if c == 'CL' else 'metrics_vs_gold'}/{s}.metrics.jsonl")  # CL is checked against gold only
        for m in ("nli_support", "nli_contradicted", "words"): q["vs_gold", m, c] = per_turn(False, m, s, None, gold)
        q["vs_gold", "unsupported", c] = {k: 1 - v for k, v in q["vs_gold", "nli_support", c].items()}
        if c != "CL": q["vs_top5", "unsupported", c] = {k: 1 - v for k, v in per_turn(False, "nli_support", s, None, where(f"metrics/{s}.metrics.jsonl")).items()}
        if phrases:
            ans = load(f.one(f"gen/{s}/answers.jsonl")); flags = load(f"{gold}/{s}.metrics.jsonl"); claims = {}
            for k, r in ans.items():
                sents = [x for x in SENT.split(r["answer"].strip()) if len(x.split()) >= 3]; assert len(sents) == len(flags[k]["supported"]), k
                if sents: claims[k] = sum(not ok and not no_answer(x) for x, ok in zip(sents, flags[k]["supported"])) / len(sents)
            q["abstention", "rate", c] = {k: float(no_answer(r["answer"])) for k, r in ans.items()}
            q["vs_gold", "unsupported_not_abstaining", c] = claims
    ok, d = drift(a, turns); judge = a.oracle_rejudge or a.oracle_judge
    for j in JUDGES: q |= {(j, m, "ORACLE"): per_turn(True, m, ORACLE, f"{judge}/{j}", None) for m in ("macro", *DIMS)}
    q |= {("vs_gold", m, "ORACLE"): per_turn(False, m, ORACLE, None, a.oracle_metrics) for m in ("nli_support", "nli_contradicted", "words")}
    q["vs_gold", "unsupported", "ORACLE"] = {k: 1 - v for k, v in q["vs_gold", "nli_support", "ORACLE"].items()}
    by = {"overall": lambda k: "all turns", "gold_coverage": lambda k: turns[k]["stratum"], "gold_in_top5": lambda k: str(turns[k]["gold_in_top5"]),
          "depth": lambda k: depth(k[1]), "domain": lambda k: k[0]}

    def compare(x, y, measures, groups):
        out = []
        for src, m in measures:
            v, w = q[src, m, x], q[src, m, y]; keys = v.keys() & w.keys()
            for g in groups:
                for b in sorted({by[g](k) for k in keys}):
                    ks = sorted(k for k in keys if by[g](k) == b); out.append(((f"{x} - {y}", f"{src} {m}", g, b), {k: v[k] for k in ks}, {k: w[k] for k in ks}))
        return out

    def run(jobs):
        jobs = [(*j, a.n) for j in jobs]
        if workers < 2: return dict(map(_test, jobs))
        with ProcessPoolExecutor(workers) as ex: return dict(ex.map(_test, jobs))

    nli = [("vs_gold", m) for m in ("unsupported", "nli_contradicted", "words")]
    blocked = not ok and not a.oracle_rejudge
    jobs = compare("B", "ORACLE", nli + ([] if blocked else [(j, m) for j in JUDGES for m in ("macro", *DIMS)]), list(by)) if "B" in a.systems else []
    more = [("abstention", "rate"), ("vs_gold", "unsupported_not_abstaining")] if phrases else []
    if "BA" in a.systems: jobs += compare("BA", "B", nli + more + [("vs_top5", "unsupported")] + [(j, m) for j in JUDGES for m in ("macro", *DIMS)], ["overall", "gold_coverage"])
    if "CL" in a.systems: jobs += compare("CL", "B", nli + more + [("J1", m) for m in ("macro", *DIMS)], ["overall", "gold_coverage"])
    tables = collections.defaultdict(dict)
    for (pair, m, g, b), r in run(jobs).items(): tables[pair].setdefault(m, {}).setdefault(g, {})[b] = r
    return {"drift": {"within_limits": ok, "sessions": d, "judge_comparison_with_ORACLE": "BLOCKED: re-judge ORACLE with both judges" if blocked else "allowed"},
            "BA_rule": ba_rule(q, turns, run) if "BA" in a.systems else "BA was not run: B is the 2c system", "comparisons": tables,
            "note": "Proxy scores from open judge models, not official scores. Only BA_rule is a decision; every other interval is descriptive and unadjusted."}


def retrieval(a, turns):
    from reteco.evaluation import per_topic, read_qrels, read_run
    v = {}
    for d in sorted({d for d, _ in turns}):
        r = per_topic(read_qrels(f"{a.data}/track2_recor/{d}/qrels_train.txt"), read_run(a.runs.format(domain=d))); v |= {(d, t): m for t, m in r.items() if (d, t) in turns}
    assert v.keys() == turns.keys(), "the runs do not cover the registered turns"
    of = lambda ks, m: means({k: v[k][m] for k in ks})["domain_macro"]
    return {m: {"domain_macro": of(v, m), "by_domain": {d: of([k for k in v if k[0] == d], m) for d in sorted({k[0] for k in v})},
                "by_depth": {b: of([k for k in v if depth(k[1]) == b], m) for b in sorted({depth(k[1]) for k in v})}} for m in ("nDCG@10", "R@5", "MRR")}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dirs", nargs="+", required=True)
    for x in ("commit", "oracle_judge", "out"): ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--systems", nargs="+", default=["B", "CL", "BA"], choices=list(SYS)); ap.add_argument("--oracle_rejudge", default="")
    ap.add_argument("--oracle_metrics", default=f"{ROOT}/results/phase2b/select/out/metrics"); ap.add_argument("--phrases", default="")
    ap.add_argument("--runs", default=""); ap.add_argument("--data", default=f"{ROOT}/data/reteco_v1.1")
    ap.add_argument("--n", type=int, default=10000, help="resamples; the plan says 10,000 (fewer only in tests)"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    if "B" not in a.systems: ap.error("B is required: every comparison uses it")
    turns = registered(); assert len(turns) == 1669
    problems, info = check(a, turns); res = {"problems": problems, "outputs": info, "resamples": a.n, "systems": a.systems}
    if not problems:
        res |= analyze(a, turns, a.workers)
        if a.runs: res["retrieval_A"] = retrieval(a, turns)
    json.dump(res, open(a.out, "w"), indent=1)
    print("INCOMPLETE, no results:\n  " + "\n  ".join(problems[:20]) if problems else json.dumps({"drift": res["drift"]["within_limits"], "BA_rule": res["BA_rule"]}, indent=1)[:3000])
    return res


if __name__ == "__main__":
    sys.exit(1 if main()["problems"] else 0)
