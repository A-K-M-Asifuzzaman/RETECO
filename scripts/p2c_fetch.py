"""Fetch the finished Phase 2C pilot and check it. Read-only on Kaggle: never starts a run.
Every Kaggle call first asks the CLI who is signed in and stops unless it is the authorized account (ACCOUNT); signed out
also stops. Inherited KAGGLE_* settings are ignored.
Exit codes: 0 fetched and checked; 3 not run yet or still running (nothing written); 1 anything else.
usage: p2c_fetch.py OUT_DIR [--kernel OWNER/SLUG]   (OUT_DIR must not exist)"""
import argparse, glob, json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = f"{ROOT}/notebooks/kaggle/reteco-p2c-pilot/reteco-p2c-pilot.ipynb"
ACCOUNT = "asifxzaman"


def cli(*a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE")} | {"KAGGLE_CONFIG_DIR": tempfile.mkdtemp()}
    r = subprocess.run(["kaggle", *a], env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def kaggle(*a):
    m = re.search(r"username: (\S+)", cli("config", "view")[1]); who = m[1] if m else None
    if who != ACCOUNT:
        sys.exit(f"stopped: Kaggle is signed in as {who}, only {ACCOUNT} is authorized")
    return cli(*a)


def code(path):
    """The code cells as text; Kaggle may re-wrap the source list and add its own metadata, which does not matter."""
    c = ["".join(x["source"]).strip() for x in json.load(open(path))["cells"] if x["cell_type"] == "code"]
    return [x for x in c if x]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--kernel", default=f"{ACCOUNT}/reteco-p2c-pilot"); a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    rc, s = kaggle("kernels", "status", a.kernel)
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', s)
    if rc or not m:
        print("not run yet, or a different notebook name:", s.strip()[:200]); sys.exit(3)
    if m[1].upper() in ("RUNNING", "QUEUED", "NEW_SCRIPT"):
        print("still", m[1]); sys.exit(3)
    print("Kaggle status:", m[1])
    with tempfile.TemporaryDirectory() as t:
        rc, s = kaggle("kernels", "pull", a.kernel, "-p", t); got = glob.glob(f"{t}/*.ipynb")
        assert not rc and len(got) == 1, s
        assert code(got[0]) == code(NB), "the notebook that ran is not the approved one"
    print("notebook code identical to the approved one")
    rc, s = kaggle("kernels", "output", a.kernel, "-p", a.out, "--page-size", "200")
    assert not rc and os.path.isdir(f"{a.out}/out"), s[-800:]
    commit = re.search(r"\nGIT, BUDGET_H.*? = '([0-9a-f]{40})'", code(NB)[0])[1]
    subprocess.run([sys.executable, f"{ROOT}/scripts/p2c_pilot_report.py", "--out_dir", f"{a.out}/out", "--commit", commit, "--out", f"{a.out}/report.json"], check=True)


if __name__ == "__main__":
    main()
