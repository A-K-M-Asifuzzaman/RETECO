"""The launch guard refuses every condition it promises to refuse, and does not start anything without --go."""
import datetime as dt, hashlib, json, os, sys

sys.path.insert(0, f"{os.path.dirname(os.path.abspath(__file__))}/../scripts")
import p2c_fetch, p2c_launch  # noqa: E402
from p2c_launch import APPROVED, NB, problems  # noqa: E402

now = dt.datetime(2026, 12, 26, 1); G = {"used": "0.00h", "remaining": "30.00h", "refreshAt": "2027-01-02T00:00:00"}
P = lambda sha=APPROVED, st={"a/x": "COMPLETE"}, ok=True, **g: problems(sha, G | g, st, ok, now)
assert hashlib.sha256(open(NB, "rb").read()).hexdigest() == APPROVED
assert json.load(open(f"{os.path.dirname(NB)}/kernel-metadata.json"))["id"] == f"{p2c_fetch.ACCOUNT}/reteco-p2c-pilot"
assert len(P()) == (0 if p2c_launch.POLICY_CLEARED else 1)  # the committed value is respected
p2c_launch.POLICY_CLEARED = False; assert len(P()) == 1 and "policy" in P()[0]
p2c_launch.POLICY_CLEARED = True
assert P() == [] and P(remaining="3.50h") == []
for bad in (P(sha="0"), P(remaining="3.49h"), P(refreshAt="2026-12-26T02:30:00"), P(st={"a/x": "RUNNING"}), P(st={"a/x": "QUEUED"}), P(st={"a/x": None}),
            P(st={"a/reteco-p2c-pilot": "COMPLETE"}), P(st={"a/reteco-p2c-pilot": "ERROR"}), P(ok=False)):
    assert len(bad) == 1, bad
assert any("no launch before" in x for x in problems(APPROVED, G, {}, True, dt.datetime(2026, 12, 25, 23)))
for view, passes in (("- username: asifxzaman", True), ("- username: someone-else", False), ("- username: None", False), ("You must log in", False)):
    calls = []; p2c_fetch.cli = lambda *a: (calls.append(a), (0, view if a[0] == "config" else "done"))[1]
    try: ran = p2c_fetch.kaggle("kernels", "push") == (0, "done")
    except SystemExit: ran = False
    assert ran == passes and (("kernels", "push") in calls) == passes, view
print("test_p2c_launch: ok; only asifxzaman passes (other account and signed-out are stopped before the call), 11 refusals, approved notebook unchanged")
