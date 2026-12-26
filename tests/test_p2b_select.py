"""Regression tests for scripts/p2b_select.py on made-up judge scores (temporary files; no real S score is read).
1. Full precision: Granite's J1 mean is above the others by less than 4-decimal rounding can show; it must be the leader.
2. Valid-score gate: 1,669 records are present, but one score is missing / null / out of range, or a record is duplicated
   or a turn is absent -> no selection, and the deficiency is reported with its count.
usage: test_p2b_select.py [SELECTOR.py]   (default: scripts/p2b_select.py)"""
import glob, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SEL = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/scripts/p2b_select.py"
GEN, DES = f"{ROOT}/results/phase2b/select/out/gen", f"{ROOT}/results/phase2b/judge_d/out"
Q9, GR, Q4 = "S_qwen35_9b_P1", "S_granite42_8b_P1", "S_qwen35_4b_P1"
DIMS = ["correctness", "completeness", "relevance", "coherence", "faithfulness"]
KEYS = [(r["domain"], r["turn_id"]) for r in map(json.loads, open(f"{GEN}/{Q9}/answers.jsonl"))]


def run(edit):
    """edit(judge, system, records) changes the all-3 baseline in place; returns (result, printed output)."""
    with tempfile.TemporaryDirectory() as t:
        for j in ("J1", "J2"):
            os.makedirs(f"{t}/{j}"); ref = json.load(open(sorted(glob.glob(f"{DES}/{j}/*.meta.json"))[0]))
            for s in (Q9, GR, Q4):
                recs = [{"domain": d, "turn_id": k, "score": dict.fromkeys(DIMS, 3)} for d, k in KEYS]
                edit(j, s, recs)
                open(f"{t}/{j}/{s}.scores.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in recs))
                json.dump({**ref, "system": s, "n": len(recs)}, open(f"{t}/{j}/{s}.meta.json", "w"))
        o = subprocess.run([sys.executable, SEL, "--judge_dir", t, "--gen_dir", GEN, "--design_dir", DES, "--out", f"{t}/r.json"], capture_output=True, text=True)
        assert o.returncode == 0, o.stderr[-800:]
        return json.load(open(f"{t}/r.json")), o.stdout


def nudge(j, s, recs):  # one dimension of one turn, one point higher, for Granite only
    if s == GR: recs[0]["score"]["correctness"] = 4


def broken(how):
    def edit(j, s, recs):
        if (j, s) != ("J2", GR): return
        if how == "null": recs[7]["score"]["coherence"] = None
        elif how == "absent": del recs[7]["score"]["coherence"]
        elif how == "range": recs[7]["score"]["coherence"] = 6
        elif how == "duplicate": recs.append(recs[7])
        elif how == "turn": recs.pop()
    return edit


hows = ["null", "absent", "range", "duplicate", "turn"]
with ThreadPoolExecutor(3) as ex:
    res = list(ex.map(run, [nudge] + [broken(h) for h in hows]))
r, _ = res[0]; m = {s: r["macro"][f"J1 {s}"] for s in (Q9, GR, Q4)}
assert m[GR]["domain_macro"] == m[Q9]["domain_macro"] == m[Q4]["domain_macro"], "the nudge must vanish at 4 decimals"
assert r["selection"]["j1_leader"] == GR, ("leader taken from rounded means", r["selection"])
assert 0 < m[GR]["domain_macro_full"] - m[Q9]["domain_macro_full"] < 5e-5
assert r["selection"]["selected"] == Q4 and r["selection"]["by_tie_break"]  # not significant -> registered tie-break
for h, (r, out) in zip(hows, res[1:]):
    assert r["selection"] is None and "INCOMPLETE, no selection" in out and "pairs" not in r, (h, r.get("selection"))
    assert all(f"J2 {GR}" in p for p in r["completeness"]["problems"]), (h, r["completeness"]["problems"])
    if h in ("null", "absent", "range"):
        c = r["completeness"]["outputs"][f"J2 {GR}"]
        assert (c["records"], c["valid_macro"], c["invalid_by_dim"]["coherence"]) == (1669, 1668, 1), (h, c)
print("test_p2b_select: ok; full-precision leader; no selection on null / absent / out-of-range score, duplicate or missing turn")
