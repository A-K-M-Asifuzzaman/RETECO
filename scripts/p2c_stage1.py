"""Check, launch and fetch the Stage 1 sessions of Phase 2C (docs/phase2c/AMENDMENT_2_STAGE1.md), one at a time.
  approve COMMIT           after building all notebooks at COMMIT: record their SHA-256 (results/phase2c/stage1/approved.json)
  check SESSION            read-only; prints every reason not to launch
  launch SESSION --go "who approved, when"   the same checks, then one push. No retry.
  fetch SESSION            after the end: compare the notebook that ran, download to results/phase2c/stage1/SESSION, log the quota
Every Kaggle call stops unless the authorized account is signed in (p2c_fetch.kaggle)."""
import argparse, datetime as dt, glob, hashlib, json, os, re, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2c_fetch import ACCOUNT, ROOT, code, kaggle  # noqa: E402
from p2c_launch import LOG, NEED_BEFORE_REFRESH_H, POLICY_CLEARED  # noqa: E402

UPPER_H = {"b-gen": 4.8, "b-judge": 4.9, "cl": 6.6, "ba-gen": 4.8, "ba-judge": 4.9}  # upper estimates, charged = wall hours
CEILING_H, AFTER = 27.0, {"b-judge": ["b-gen"], "cl": ["b-judge"], "ba-gen": ["cl"], "ba-judge": ["ba-gen"]}
S1 = f"{ROOT}/results/phase2c/stage1"; LEAD_LIST = f"{ROOT}/results/phase2c/g4/lead_phrases.json"
LEDGER = os.path.expanduser("~/.config/kaggle-accounts/gpu_allocation.json"); ACTIVE = ("RUNNING", "QUEUED", "NEW_SCRIPT")
nb = lambda s: f"{ROOT}/notebooks/kaggle/reteco-p2c-{s}/reteco-p2c-{s}.ipynb"


def problems(s, sha, approved, gpu, status, done, spent, ledger_running, lead_list, now):
    """status: {kernel: state}, None = unreadable; done: {session: fetched and complete}; spent: charged Stage 1 hours."""
    left = float(gpu["remaining"].rstrip("h")); wait = (dt.datetime.fromisoformat(gpu["refreshAt"]) - now).total_seconds() / 3600
    out = []
    if sha != approved: out.append("the notebook is not the approved one")
    if not POLICY_CLEARED: out.append("Kaggle's account rule is not recorded as met")
    if left < UPPER_H[s]: out.append(f"{left} GPU-hours left, {UPPER_H[s]} needed")
    if spent + UPPER_H[s] > CEILING_H: out.append(f"{spent:.2f} h charged + {UPPER_H[s]} h would exceed the ceiling of {CEILING_H}")
    if wait < UPPER_H[s] + NEED_BEFORE_REFRESH_H: out.append(f"the quota refreshes in {wait:.1f} h; the charge could not be measured")
    out += [f"{p} has not finished completely" for p in AFTER.get(s, []) if not done.get(p)]
    out += [f"the shared ledger says {r} is running" for r in ledger_running]
    if s.startswith("ba") and not lead_list: out.append("G4 is open: the research lead's phrase list is missing")
    for k, v in status.items():
        if v is None: out.append(f"state of {k} could not be read")
        elif v in ACTIVE: out.append(f"{k} is {v}")
        elif k.endswith(f"/reteco-p2c-{s}"): out.append(f"{s} has already been run ({v}); a rerun needs its own approval")
    return out


def quota():
    rc, q = kaggle("-W", "quota", "--format", "json"); assert not rc, q[-400:]
    return next(x for x in json.loads(q[q.index("["):q.rindex("]") + 1]) if x["resource"] == "GPU")


def state(k):
    rc, s = kaggle("kernels", "status", k); m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', s)
    return m[1].upper() if m and not rc else None


def log(gpu, context, **more):
    row = {"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "account": ACCOUNT, "source": "kaggle quota --format json (read-only)", "gpu_used_h": float(gpu["used"].rstrip("h")),
           "gpu_remaining_h": float(gpu["remaining"].rstrip("h")), "gpu_total_h": float(gpu["total"].rstrip("h")), "refresh_at": gpu["refreshAt"], "context": context, **more}
    open(LOG, "a").write(json.dumps(row) + "\n"); return row


def charged(rows):
    """Quota used after minus before, summed over the Stage 1 sessions in the log; a session still open counts at its upper estimate."""
    before, tot = {}, 0.0
    for r in rows:
        if r.get("stage1") and r["when"] == "before": before[r["stage1"]] = r["gpu_used_h"]
        elif r.get("stage1"): tot += r["gpu_used_h"] - before.pop(r["stage1"])
    return tot + sum(UPPER_H[s] for s in before)


def ledger(s, st, h=None):
    d = json.load(open(LEDGER)); name = f"phase2c-stage1-{s}"
    row = next((r for r in d["runs"] if (r["project"], r["run"]) == ("RETECO", name)), None)
    if not row: row = {"project": "RETECO", "run": name}; d["runs"].append(row)
    row |= {"cap_h": UPPER_H[s], "state": st, "charged_h": h, "note": "approved by the research lead 27 Dec 2026; cap is the upper estimate"}
    json.dump(d, open(LEDGER + ".tmp", "w"), indent=1); os.replace(LEDGER + ".tmp", LEDGER)


def complete(s):
    f = f"{S1}/{s}/out/session_meta.json"; return os.path.exists(f) and json.load(open(f))["complete"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["approve", "check", "launch", "fetch"]); ap.add_argument("what"); ap.add_argument("--go", default=""); a = ap.parse_args()
    if a.cmd == "approve":
        sha = {}
        for s in UPPER_H:
            assert f"= '{a.what}'" in code(nb(s))[0], (s, "not built at this commit"); sha[s] = hashlib.sha256(open(nb(s), "rb").read()).hexdigest()
        os.makedirs(S1, exist_ok=True); assert not os.path.exists(f"{S1}/approved.json"), "already recorded"
        json.dump({"code_commit": a.what, "notebook_sha256": sha}, open(f"{S1}/approved.json", "w"), indent=1); return
    s = a.what; assert s in UPPER_H, sorted(UPPER_H); kid = f"{ACCOUNT}/reteco-p2c-{s}"; rows = [json.loads(x) for x in open(LOG)]
    if a.cmd == "fetch":
        st = state(kid); print("Kaggle status:", st)
        if st is None or st in ACTIVE: sys.exit(3)
        assert not os.path.exists(f"{S1}/{s}"), f"{S1}/{s} exists"
        with tempfile.TemporaryDirectory() as t:
            rc, o = kaggle("kernels", "pull", kid, "-p", t); got = glob.glob(f"{t}/*.ipynb"); assert not rc and len(got) == 1, o
            assert code(got[0]) == code(nb(s)), "the notebook that ran is not the approved one"
        g = quota(); before = next(r for r in reversed(rows) if r.get("stage1") == s and r["when"] == "before")
        r = log(g, f"after {kid} ended ({st})", stage1=s, when="after"); h = round(r["gpu_used_h"] - before["gpu_used_h"], 2); ledger(s, "done", h)
        rc, o = kaggle("kernels", "output", kid, "-p", f"{S1}/{s}", "--page-size", "200"); assert not rc, o[-800:]
        m = json.load(open(f"{S1}/{s}/out/session_meta.json")); print(json.dumps({"charged_h": h, "wall_h": m["wall_hours"], "complete": m["complete"], "steps": m["step_results"], "peak_mib": m["peak_gpu_mem_mib"]}, indent=1)); return
    gpu = quota(); rc, o = kaggle("kernels", "list", "--mine", "--page-size", "50", "--sort-by", "dateRun"); assert not rc, o[-400:]
    mine = [k for k in re.findall(r"^([\w-]+/[\w-]+)\s", o, re.M) if k.startswith(f"{ACCOUNT}/")]
    status = {k: state(k) for k in dict.fromkeys(mine[:8] + [k for k in mine if k == kid])}
    running = [f"{r['project']} {r['run']}" for r in json.load(open(LEDGER))["runs"] if r["state"] in ("running", "waiting")]
    bad = problems(s, hashlib.sha256(open(nb(s), "rb").read()).hexdigest(), json.load(open(f"{S1}/approved.json"))["notebook_sha256"][s], gpu, status,
                   {x: complete(x) for x in UPPER_H}, charged(rows), running, os.path.exists(LEAD_LIST), dt.datetime.now(dt.timezone.utc).replace(tzinfo=None))
    print(json.dumps({"kernel": kid, "gpu": gpu, "recent": status, "stage1_charged_h": round(charged(rows), 2), "refused_because": bad}, indent=1))
    if bad: sys.exit(1)
    if a.cmd == "check" or not a.go: print("checks pass; nothing started"); return
    log(gpu, f"immediately before launching {kid}; approval: {a.go}", stage1=s, when="before"); ledger(s, "running")
    rc, o = kaggle("kernels", "push", "-p", os.path.dirname(nb(s))); print(o); sys.exit(rc)


if __name__ == "__main__":
    main()
