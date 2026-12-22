"""A simulated long-running notebook step for the budget-guard tests (no GPU, no data).

usage: sim_step.py OUT SECONDS [--spawn] [--ignore_term]
Writes one line to OUT every 0.1 s for SECONDS (a partial result), and OUT.pids with its own pid and, with --spawn, a
child and a grandchild that sleep for an hour in the same process group. On SIGTERM it writes 'TERM' and exits unless
--ignore_term, which leaves only SIGKILL to stop it."""
import os, signal, subprocess, sys, time

out, secs = sys.argv[1], float(sys.argv[2])
pids = [os.getpid()]
if "--spawn" in sys.argv:  # child = shell, grandchild = its sleep
    c = subprocess.Popen(["sh", "-c", "sleep 3600 & echo $!; wait"], stdout=subprocess.PIPE, text=True)
    pids += [c.pid, int(c.stdout.readline())]
open(out + ".pids", "w").write(" ".join(map(str, pids)))
f = open(out, "a", buffering=1)


def term(*_):
    f.write("TERM\n"); f.close(); sys.exit(143)


signal.signal(signal.SIGTERM, signal.SIG_IGN if "--ignore_term" in sys.argv else term)
t0 = time.time()
while time.time() - t0 < secs:
    f.write(f"line {time.time() - t0:.1f}\n"); time.sleep(0.1)
f.write("DONE\n")
