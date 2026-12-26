"""Pre-launch checks for the Phase 2C pilot on the authorized Kaggle account, and the launch itself. Without --go it only checks.
Refuses unless: the notebook is byte-identical to the approved one, the login is the authorized account (p2c_fetch.py), no
other session of that account is queued or running, the pilot has not been run before, at least 3.5 GPU-hours remain and
the weekly refresh is more than 2 hours away. It also refuses before NOT_BEFORE and while POLICY_CLEARED is False.
With --go it logs the quota and the approval, then pushes once. No retry.
usage: p2c_launch.py [--go "who approved the launch, and when"]"""
import argparse, datetime as dt, hashlib, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2c_fetch import ACCOUNT, ROOT, NB, kaggle  # noqa: E402

APPROVED = "1ff4bd2f57743346683c633d46d2e72c9e358571f64a8691576c02f2c8daa28f"  # notebook at commit a88869b
NEED_H, NEED_BEFORE_REFRESH_H = 3.5, 2
NOT_BEFORE = dt.datetime(2026, 12, 26)  # UTC; earliest approved start
# Kaggle's own rule, not ours: one active account per person (Terms of Use, effective 22 June 2025, kaggle.com/terms).
# Set to True, in a commit, on the account holder's dated confirmation of having exactly one. No letter from Kaggle is needed.
# Met on 26 Dec 2026; evidence in docs/phase2c/EXECUTION_PLAN.md, section 9.
POLICY_CLEARED = True
LOG = f"{ROOT}/results/phase2c/quota_log.jsonl"


def problems(sha, gpu, status, owner_ok, now):
    """gpu: the GPU row of `kaggle quota`; status: {kernel: state} of the account's recent kernels, None = could not read."""
    left = float(gpu["remaining"].rstrip("h")); wait = (dt.datetime.fromisoformat(gpu["refreshAt"]) - now).total_seconds() / 3600
    out = []
    if sha != APPROVED: out.append("the notebook is not the approved one")
    if not owner_ok: out.append("kernel-metadata.json does not name the allowed account")
    if now < NOT_BEFORE: out.append(f"no launch before {NOT_BEFORE} UTC")
    if not POLICY_CLEARED: out.append("Kaggle's account-policy rule (one active account per person) is not recorded as met")
    if left < NEED_H: out.append(f"{left} GPU-hours left, {NEED_H} needed; next refresh {gpu['refreshAt']} UTC")
    if wait < NEED_BEFORE_REFRESH_H: out.append(f"the quota refreshes in {wait:.1f} h; the charge could not be measured")
    for k, v in status.items():
        if v is None: out.append(f"state of {k} could not be read")
        elif v in ("RUNNING", "QUEUED", "NEW_SCRIPT"): out.append(f"{k} is {v}")
        elif k.endswith("/reteco-p2c-pilot"): out.append(f"the pilot has already been run ({v}); a rerun needs its own approval")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--go", default=""); a = ap.parse_args()
    d = os.path.dirname(NB); kid = json.load(open(f"{d}/kernel-metadata.json"))["id"]; owner = kid.split("/")[0]
    rc, q = kaggle("-W", "quota", "--format", "json"); assert not rc, q[-400:]
    gpu = next(x for x in json.loads(q[q.index("["):q.rindex("]") + 1]) if x["resource"] == "GPU")
    rc, s = kaggle("kernels", "list", "--mine", "--page-size", "50", "--sort-by", "dateRun"); assert not rc, s[-400:]
    mine = re.findall(r"^([\w-]+/[\w-]+)\s", s, re.M); mine = [k for k in mine if k.startswith(f"{owner}/")]
    status = {}
    for k in dict.fromkeys(mine[:8] + [k for k in mine if k == kid]):  # a session lasts at most 12 h, so the latest runs suffice
        rc, s = kaggle("kernels", "status", k); m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', s); status[k] = m[1].upper() if m and not rc else None
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    bad = problems(hashlib.sha256(open(NB, "rb").read()).hexdigest(), gpu, status, owner == ACCOUNT, now)
    print(json.dumps({"kernel": kid, "gpu": gpu, "recent": status, "refused_because": bad}, indent=1))
    if bad: sys.exit(1)
    if not a.go: print("checks pass; nothing started (no --go)"); return
    row = {"utc": now.isoformat(timespec="seconds") + "Z", "account": owner, "source": "kaggle quota --format json (read-only)", "gpu_used_h": float(gpu["used"].rstrip("h")),
           "gpu_remaining_h": float(gpu["remaining"].rstrip("h")), "gpu_total_h": float(gpu["total"].rstrip("h")), "refresh_at": gpu["refreshAt"], "context": f"immediately before launching {kid}; approval: {a.go}"}
    open(LOG, "a").write(json.dumps(row) + "\n")
    rc, s = kaggle("kernels", "push", "-p", d); print(s); sys.exit(rc)


if __name__ == "__main__":
    main()
