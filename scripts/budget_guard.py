"""Charged-GPU budget guard for Kaggle sessions (stdlib only; make_p2b_kernel.py pastes this file verbatim into the notebook).

The notebook cannot see the container start-up before its first line or the output saving after its last, so V minutes
are allowed for both. For a charged budget B on G GPUs, a whole-session cap C and a target R <= C for full shutdown:

    work stop    = min(R, 60 * B / G) - V - F   minutes after the notebook's first line: running work is ended, none starts
    emergency    = min(C, 60 * B / G) - V       minutes: whatever is still running, the process is made to exit
    estimated charged GPU-hours = G * (wall_hours + V / 60), a deliberate over-estimate: G = 2 charged hours per wall hour,
                                  while two quota readings on 22 Dec 2026 showed about 1 (results/phase2c/quota_log.jsonl)
    actual charged GPU-hours    = quota used after - quota used before, read by the account owner from Kaggle

These are wall-clock limits. They bound the charge only as far as Kaggle bills at most G hours per wall-clock hour and V
covers the unseen time; they do not guarantee Kaggle's exact figure.

Every command (clone, pip, data download and each step) runs in its own process group and is ended (SIGTERM, then
SIGKILL after a grace period) at the work stop; F minutes are kept to write session_meta.json. A step starts only if its
stated minimum time fits before the work stop; after a kill or a refusal no further step starts. Files a step has
already written are left in place. A descendant that calls setsid() itself would escape the group kill; it still ends
when the notebook ends, because the commit session stops with the notebook."""
import os, signal, subprocess, threading, time

GPUS, UNSEEN_MIN, FINAL_MIN, GRACE_S = 2, 10, 3, 30
RUNNING = set()  # process groups the emergency stop has to end


def emergency_min(budget_h: float, cap_min: float, gpus: int = GPUS, unseen_min: float = UNSEEN_MIN) -> float:
    return min(cap_min, 60 * budget_h / gpus) - unseen_min


def work_stop_min(budget_h: float, cap_min: float, target_min: float) -> float:
    return emergency_min(budget_h, min(cap_min, target_min)) - FINAL_MIN


def arm_emergency(at: float, save, code: int = 70):
    """At time `at`, end every running group, save what is known and make the process exit, even if the main thread hangs."""
    def fire():
        hard = threading.Timer(20, os._exit, (code,)); hard.daemon = True; hard.start()  # saving may hang as well
        for pid in list(RUNNING):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            save()
        finally:
            os._exit(code)
    t = threading.Timer(max(0.0, at - time.time()), fire); t.daemon = True; t.start()
    return t


def charged_estimate(wall_s: float, gpus: int = GPUS, unseen_min: float = UNSEEN_MIN) -> float:
    return round(gpus * (wall_s / 3600 + unseen_min / 60), 3)


def run_guarded(cmd, deadline: float, grace: float = GRACE_S, **kw):
    """Run cmd in a new process group; at the deadline end the whole group. Returns (returncode or 'killed_budget', wall_s)."""
    s0 = time.time()
    p = subprocess.Popen(cmd, start_new_session=True, **kw); RUNNING.add(p.pid)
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
            except PermissionError:  # macOS says this when only dead, unreaped members are left; still try SIGKILL
                pass
        p.wait()
        return "killed_budget", round(time.time() - s0, 1)
    finally:
        RUNNING.discard(p.pid)


def run_steps(cmds, need_s, deadline: float, keep_going: bool, on_step=lambda out: None):
    """Run commands in order; on_step sees the records after each. Returns one record per command; nothing starts after a kill, a refusal or (unless keep_going) a failure."""
    out, stop = [], ""
    for cmd, need in zip(cmds, need_s):
        if not stop and deadline - time.time() < need:
            stop = "not_started_budget"
        if stop:
            out.append({"rc": stop, "wall_s": 0, "need_s": need}); on_step(out)
            continue
        r, w = run_guarded(cmd, deadline)
        out.append({"rc": r, "wall_s": w, "need_s": need}); on_step(out)
        if r == "killed_budget":
            stop = "not_started_budget"
        elif r and not keep_going:
            stop = "not_started_after_failure"
    return out
