"""Budget-guard tests with simulated long-running steps (tests/sim_step.py): no GPU, no data, about 15 s.

1. The pilot's numbers: 3.5 charged GPU-hours, 80-minute session cap, 2 GPUs -> a 70-minute in-notebook ceiling, and
   the estimate at that ceiling stays inside the budget.
2. A step that outlives the deadline is killed with its child and grandchild, its partial output stays on disk, and no
   later step starts.
3. A step that ignores SIGTERM is still killed (SIGKILL after the grace period).
4. A step whose minimum time no longer fits is not started, and nothing after it starts.
5. Without keep_going a failed step stops the run; with it the run goes on.
6. A built notebook carries budget_guard.py verbatim, its budget, and compiles."""
import json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, f"{ROOT}/scripts")
from budget_guard import ceiling_min, charged_estimate, run_guarded, run_steps

SIM = [sys.executable, f"{HERE}/sim_step.py"]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a reaped-later zombie counts as gone
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


# 1. the formula
assert ceiling_min(3.5, 80) == 70 and charged_estimate(70 * 60) == round(2 * 80 / 60, 3) <= 3.5
assert ceiling_min(1.0, 80) == 20  # a small budget binds before the wall cap
d = tempfile.mkdtemp()
a, b, c = f"{d}/a.txt", f"{d}/b.txt", f"{d}/c.txt"

# 2. kill at the deadline: whole group, partial output kept, later steps refused
t0 = time.time()
res = run_steps([SIM + [a, "600", "--spawn"], SIM + [b, "1"], SIM + [c, "1"]], [0, 0, 0], time.time() + 3, keep_going=True)
assert [r["rc"] for r in res] == ["killed_budget", "not_started_budget", "not_started_budget"], res
assert time.time() - t0 < 3 + 35, "kill took longer than the grace period"
pids = list(map(int, open(a + ".pids").read().split()))
assert len(pids) == 3 and not any(alive(p) for p in pids), [(p, alive(p)) for p in pids]
lines = open(a).read().splitlines()
assert len(lines) > 10 and lines[-1] == "TERM", lines[-3:]  # partial result on disk, closed on SIGTERM
assert not os.path.exists(b) and not os.path.exists(c)

# 3. SIGTERM ignored -> SIGKILL after the grace period
r, w = run_guarded(SIM + [f"{d}/i.txt", "600", "--ignore_term", "--spawn"], time.time() + 1, grace=2)
pids = list(map(int, open(f"{d}/i.txt.pids").read().split()))
assert r == "killed_budget" and 2.5 < w < 10 and not any(alive(p) for p in pids), (r, w)
assert "TERM" not in open(f"{d}/i.txt").read()

# 4. minimum time does not fit -> not started, nor anything after it
res = run_steps([SIM + [f"{d}/n1.txt", "0.2"], SIM + [f"{d}/n2.txt", "0.2"], SIM + [f"{d}/n3.txt", "0.2"]],
                [0, 3600, 0], time.time() + 60, keep_going=True)
assert [r["rc"] for r in res] == [0, "not_started_budget", "not_started_budget"], res
assert os.path.exists(f"{d}/n1.txt") and not os.path.exists(f"{d}/n2.txt") and not os.path.exists(f"{d}/n3.txt")

# 5. failure handling
fail = [sys.executable, "-c", "raise SystemExit(3)"]
res = run_steps([fail, SIM + [f"{d}/f.txt", "0.2"]], [0, 0], float("inf"), keep_going=False)
assert [r["rc"] for r in res] == [3, "not_started_after_failure"] and not os.path.exists(f"{d}/f.txt"), res
res = run_steps([fail, SIM + [f"{d}/g.txt", "0.2"]], [0, 0], float("inf"), keep_going=True)
assert [r["rc"] for r in res] == [3, 0], res

# 6. the built notebook
steps = f"{d}/steps.json"; json.dump([["scripts/x.py", "--out", "{OUT}"], ["scripts/y.py"]], open(steps, "w"))
subprocess.run([sys.executable, f"{ROOT}/scripts/make_p2b_kernel.py", "t", "--steps", steps, "--git", "0" * 40, "--owner", "someone",
                "--budget_gpu_hours", "3.5", "--session_cap_min", "80", "--need_min", "12,35"], cwd=d, check=True, capture_output=True)
cell = json.load(open(f"{d}/notebooks/kaggle/t/t.ipynb"))["cells"][0]["source"]
assert open(f"{ROOT}/scripts/budget_guard.py").read() in cell
assert "GIT, BUDGET_H, CAP_MIN, KEEP = '" + "0" * 40 + "', 3.5, 80.0, False" in cell and "[720.0, 2100.0]" in cell
compile(cell, "notebook", "exec")
print("test_budget_guard: ok; kill at deadline (child + grandchild), partial output kept, later steps refused, "
      "SIGKILL fallback, minimum-time refusal, notebook carries the guard")
