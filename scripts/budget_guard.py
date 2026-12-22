"""Charged-GPU budget guard for Kaggle sessions (stdlib only; make_p2b_kernel.py pastes this file verbatim into the notebook).

Kaggle's quota counts a T4 x2 session at about two charged GPU-hours per wall-clock hour (the research lead's account
history), and the notebook cannot see the container start-up before its first line or the output saving after its last.
So, for a charged budget B on G GPUs, a whole-session wall cap C minutes and an allowance V minutes for that unseen time:

    in-notebook wall ceiling      W = min(C - V, 60 * B / G - V) minutes, counted from the notebook's first line
    estimated charged GPU-hours   E = G * (wall_hours + V / 60)      (at most G * C / 60 when W = C - V)
    actual charged GPU-hours        = quota used after - quota used before, read by the account owner from Kaggle

Every command (clone, pip, data download and each step) runs in its own process group and is killed (SIGTERM, then
SIGKILL after a grace period) at the deadline T0 + W - F, where F minutes are kept to write session_meta.json. A step
starts only if its stated minimum time fits before the deadline; after a kill or a refusal no further step starts.
Files a step has already written are left in place. A descendant that calls setsid() itself would escape the group
kill; it still ends when the notebook ends, because the commit session stops with the notebook."""
import os, signal, subprocess, time

GPUS, UNSEEN_MIN, FINAL_MIN, GRACE_S = 2, 10, 3, 30


def ceiling_min(budget_h: float, cap_min: float, gpus: int = GPUS, unseen_min: float = UNSEEN_MIN) -> float:
    return min(cap_min - unseen_min, 60 * budget_h / gpus - unseen_min)


def charged_estimate(wall_s: float, gpus: int = GPUS, unseen_min: float = UNSEEN_MIN) -> float:
    return round(gpus * (wall_s / 3600 + unseen_min / 60), 3)


def run_guarded(cmd, deadline: float, grace: float = GRACE_S, **kw):
    """Run cmd in a new process group; at the deadline end the whole group. Returns (returncode or 'killed_budget', wall_s)."""
    s0 = time.time()
    p = subprocess.Popen(cmd, start_new_session=True, **kw)
    try:
        return p.wait(timeout=None if deadline == float("inf") else max(0.0, deadline - time.time())), round(time.time() - s0, 1)
    except subprocess.TimeoutExpired:
        end = time.time() + grace  # SIGTERM first so a step can close its files, SIGKILL for whatever is left
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:  # the group outlives its leader, so the group is signalled, not the leader
                os.killpg(p.pid, sig)
                while sig == signal.SIGTERM and time.time() < end:
                    p.poll(); os.killpg(p.pid, 0); time.sleep(0.2)  # raises once every member is gone
            except ProcessLookupError:
                break
        p.wait()
        return "killed_budget", round(time.time() - s0, 1)


def run_steps(cmds, need_s, deadline: float, keep_going: bool):
    """Run commands in order. Returns one record per command; nothing starts after a kill, a refusal or (unless keep_going) a failure."""
    out, stop = [], ""
    for cmd, need in zip(cmds, need_s):
        if not stop and deadline - time.time() < need:
            stop = "not_started_budget"
        if stop:
            out.append({"rc": stop, "wall_s": 0, "need_s": need})
            continue
        r, w = run_guarded(cmd, deadline)
        out.append({"rc": r, "wall_s": w, "need_s": need})
        if r == "killed_budget":
            stop = "not_started_budget"
        elif r and not keep_going:
            stop = "not_started_after_failure"
    return out
