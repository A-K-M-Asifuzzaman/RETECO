"""Tests for p2b_select_sensitivity.py on made-up scores (temporary files; no real S judge score is read).
unanimous: J1 and J2 both clearly favour Granite -> 125/125 Granite, no tie-break.
conflicting + near zero: J2 is exactly level apart from the blanks -> 30 Granite, 20 Qwen3.5-9B, 75 Qwen3.5-4B, unresolved;
  equal blanks give a J2 difference of exactly 0, which is a tie even though the two systems' scores sit on other turns.
tie-break: nothing separates the models on J1 -> 125/125 Qwen3.5-4B, by tie-break.
incomplete: an extra missing score, a missing J1 score, a missing turn, or no missing score at all -> refused."""
import glob, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GEN, DES = f"{ROOT}/results/phase2b/select/out/gen", f"{ROOT}/results/phase2b/judge_d/out"
Q9, GR, Q4 = "S_qwen35_9b_P1", "S_granite42_8b_P1", "S_qwen35_4b_P1"
DIMS = ["correctness", "completeness", "relevance", "coherence", "faithfulness"]
KEYS = [(r["domain"], r["turn_id"]) for r in map(json.loads, open(f"{GEN}/{Q9}/answers.jsonl"))]
BLANK = KEYS.index(("earth_science", "78_turn_1"))
E = [i for i, k in enumerate(KEYS) if k[0] == "earth_science" and i != BLANK]


def run(case):
    with tempfile.TemporaryDirectory() as t:
        for j in ("J1", "J2"):
            os.makedirs(f"{t}/{j}"); ref = json.load(open(sorted(glob.glob(f"{DES}/{j}/*.meta.json"))[0]))
            for s in (Q9, GR, Q4):
                up = s == GR and case != "tie" and (j == "J1" or case != "conflict")
                recs = [{"domain": d, "turn_id": k, "score": dict.fromkeys(DIMS, 4 if up else 3)} for d, k in KEYS]
                if j == "J2" and case != "none_missing": recs[BLANK]["score"]["completeness"] = None
                if j == "J2" and s == GR and case == "conflict":
                    recs[BLANK]["score"].update({d: 3 for d in DIMS if d != "completeness"})
                    recs[E[0]]["score"]["correctness"], recs[E[1]]["score"]["relevance"] = 4, 2  # cancels exactly
                if case == "extra" and (j, s) == ("J2", Q4): recs[5]["score"]["coherence"] = None
                if case == "j1" and (j, s) == ("J1", Q4): recs[5]["score"]["coherence"] = None
                if case == "turn" and (j, s) == ("J2", Q4): recs.pop(0)
                open(f"{t}/{j}/{s}.scores.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in recs))
                json.dump({**ref, "system": s, "n": len(recs)}, open(f"{t}/{j}/{s}.meta.json", "w"))
        before = {f: open(f).read() for f in glob.glob(f"{t}/J*/*")}
        o = subprocess.run([sys.executable, f"{ROOT}/scripts/p2b_select_sensitivity.py", "--judge_dir", t, "--gen_dir", GEN, "--design_dir", DES, "--out", f"{t}/r.json"], capture_output=True, text=True)
        assert o.returncode == 0, (case, o.stderr[-800:])
        assert before == {f: open(f).read() for f in glob.glob(f"{t}/J*/*")}, "judge files were changed"
        return json.load(open(f"{t}/r.json"))


cases = ["unanimous", "conflict", "tie", "extra", "j1", "turn", "none_missing"]
with ThreadPoolExecutor(2) as ex:
    R = dict(zip(cases, ex.map(run, cases)))
u = R["unanimous"]; assert u["selected"] == GR and u["assignments_selecting"][GR] == 125 and u["by_tie_break_in"] == 0, u["assignments_selecting"]
c = R["conflict"]; assert c["selected"] is None and c["selected_model"] is None and c["status"].startswith("UNRESOLVED")
assert c["assignments_selecting"] == {Q9: 20, GR: 30, Q4: 75}, c["assignments_selecting"]
for r in c["assignments"]:
    v = r["assignment"]
    for k, sign in r["j2_signs"].items():
        x, y = k.split(" - "); assert sign == (v[x] > v[y]) - (v[x] < v[y]), r  # exact zero when the blanks are equal
    assert r["selected"] == (GR if v[GR] > max(v[Q9], v[Q4]) else Q4 if v[GR] <= v[Q4] else Q9), r
w = R["tie"]; assert w["selected"] == Q4 and w["by_tie_break_in"] == 125
b = u["impact_bound"]; lo, hi = u["J2_macro_hypothetical_range"][GR]
assert abs((hi - lo) - b["one_model_mean_max_change"]) < 1e-15 and b["turns_in_domain"] == 249 and b["domains"] == 11
for k in ("extra", "j1", "turn", "none_missing"):
    assert R[k]["selected"] is None and R[k]["status"].startswith("NOT APPLICABLE") and "assignments" not in R[k], (k, R[k]["status"])
print("test_p2b_select_sensitivity: ok; unanimous, conflicting, exact-zero J2, tie-break, and four kinds of wrong input")
