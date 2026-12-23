"""Gate G4 (abstention) in scripts/p2c_pilot_report.py, on made-up answers: rate <= 15% where all gold was retrieved, and
higher where none was. The answers only exercise the rule; they say nothing about Granite. CPU, seconds."""
import json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts"]
from p2c_pilot_report import SYS  # noqa: E402

keys = json.load(open(f"{ROOT}/results/phase2c/pilot_generate.json"))
strata = {k: v["stratum"] for k, v in json.load(open(f"{ROOT}/results/phase2c/evidence/train_oof_strata.json")).items()}
by = {s: [k for k in keys if strata[k] == s] for s in ("all", "partial", "none")}
assert {s: len(v) for s, v in by.items()} == {"all": 53, "partial": 22, "none": 45}


def g4(n_all, n_none, phrases=True, lost=0):
    """BA abstains on n_all all-gold and n_none no-gold turns; B never does; the last `lost` BA answers are missing."""
    refuse = set(by["all"][:n_all] + by["none"][:n_none])
    with tempfile.TemporaryDirectory() as d:
        for c, s in SYS.items():
            os.makedirs(f"{d}/gen/{s}")
            json.dump({k: 0 for k in ("n_turns", "refit_to_context", "empty", "hit_max_tokens", "out_tokens_mean", "load_s", "gen_s")}, open(f"{d}/gen/{s}/meta.json", "w"))
            with open(f"{d}/gen/{s}/answers.jsonl", "w") as f:
                for k in keys[:len(keys) - lost] if c == "BA" else keys:
                    dom, tid = k.split("/", 1)
                    f.write(json.dumps({"domain": dom, "turn_id": tid, "answer": "The Passages Do Not Say this." if c == "BA" and k in refuse else "A plain answer here."}) + "\n")
        json.dump(["passages do not say"], open(f"{d}/phrases.json", "w"))
        cmd = [sys.executable, f"{ROOT}/scripts/p2c_pilot_report.py", "--out_dir", d, "--commit", "0" * 40, "--out", f"{d}/r.json"]
        r = subprocess.run(cmd + (["--phrases", f"{d}/phrases.json"] if phrases else []), capture_output=True, text=True); assert not r.returncode, r.stderr[-1500:]
        r = json.load(open(f"{d}/r.json")); return r["gates"]["G4"], r["tables"]["abstention"]


g, t = g4(7, 20); assert g == "PASS", g  # 7/53 = 13.2%, 20/45 = 44.4%
assert (t["rate | all"]["BA"], t["rate | none"]["BA"], t["rate | overall"]["B"]) == (0.1321, 0.4444, 0.0), t
assert g4(8, 45)[0] == "FAIL"  # 8/53 = 15.1%, above the limit
assert g4(5, 4)[0] == "FAIL"  # 9.4% against 8.9%: not higher without evidence
assert g4(0, 0)[0] == "FAIL"  # never abstains
assert g4(7, 20, phrases=False)[0].startswith("PENDING")
assert g4(7, 20, lost=1)[0] == "NOT TESTED"  # an incomplete run cannot pass
print("test_p2c_g4: ok; limit 7 of 53 all-gold turns, no-gold rate must be higher, pending without a phrase list, not tested with a missing answer")
