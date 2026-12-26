"""The Stage 1 launch check refuses each condition it promises to refuse, and the charge is summed correctly."""
import datetime as dt, os, sys

sys.path.insert(0, f"{os.path.dirname(os.path.abspath(__file__))}/../scripts")
from p2c_stage1 import AFTER, CEILING_H, UPPER_H, charged, problems  # noqa: E402

now = dt.datetime(2026, 12, 27, 12); G = {"remaining": "42.00h", "refreshAt": "2027-01-02T00:00:00"}; ALL = dict.fromkeys(UPPER_H, True)
def P(s="b-gen", sha="x", st=None, done=ALL, spent=0.0, run=(), lead=True, **g): return problems(s, sha, "x", G | g, st or {"a/x": "COMPLETE"}, done, spent, run, lead, now)
assert all(P(s) == [] for s in UPPER_H) and sum(UPPER_H.values()) <= CEILING_H
for bad in (P(sha="y"), P(remaining="4.7h"), P(spent=22.3), P(refreshAt="2026-12-27T18:00:00"), P(run=["BLP full"]), P("ba-gen", lead=False), P("ba-judge", lead=False),
            P(st={"a/x": "RUNNING"}), P(st={"a/x": "QUEUED"}), P(st={"a/x": None}), P(st={"a/reteco-p2c-b-gen": "ERROR"}), *(P(s, done={}) for s in AFTER)):
    assert len(bad) == 1, bad
assert P("b-judge", lead=False) == P("cl", lead=False) == []  # G4 concerns BA only
R = lambda s, w, u: {"stage1": s, "when": w, "gpu_used_h": u}
assert abs(charged([{"gpu_used_h": 9}, R("b-gen", "before", 2.9), R("b-gen", "after", 7.3), {"gpu_used_h": 8}, R("b-judge", "before", 8.0)]) - (4.4 + UPPER_H["b-judge"])) < 1e-9
print("test_p2c_stage1: ok; 15 refusals, G4 blocks BA only, open sessions count at their upper estimate")
