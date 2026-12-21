"""Register an experiment: experiments/<id>/{config.yaml,metrics.json,run.log} + a row in experiments/registry.csv.
Metrics are copied verbatim from an evaluation JSON produced by scripts/evaluate_runs.py (never typed by hand)."""
import argparse, csv, datetime, json, os, shutil, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--id", required=True); ap.add_argument("--track", required=True); ap.add_argument("--sub", required=True)
ap.add_argument("--eval", required=True, help="eval_<split>.json from evaluate_runs.py")
ap.add_argument("--config", required=True, help="YAML config file describing the run")
ap.add_argument("--log", required=True); ap.add_argument("--model", default=""); ap.add_argument("--retriever", default="")
ap.add_argument("--reranker", default=""); ap.add_argument("--training", default="none"); ap.add_argument("--seed", default="")
ap.add_argument("--latency", default=""); ap.add_argument("--gpu_hours", default="0"); ap.add_argument("--notes", default=""); ap.add_argument("--commit", default="", help="commit that produced the run, if not HEAD")
a = ap.parse_args()

d = f"experiments/{a.id}"; os.makedirs(d, exist_ok=True)
shutil.copy(a.config, f"{d}/config.yaml"); shutil.copy(a.log, f"{d}/run.log")
m = json.load(open(a.eval))[a.sub]
json.dump({"source_eval_file": a.eval, "subtrack": a.sub, **m}, open(f"{d}/metrics.json", "w"), indent=1)
commit = a.commit or subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
reg = "experiments/registry.csv"
cols = ["experiment_id", "date", "git_commit", "track", "model", "retriever", "reranker", "training", "seed",
        "nDCG@10", "MRR", "Recall@10", "Recall@100", "latency", "GPU_hours", "notes"]
new = not os.path.exists(reg)
with open(reg, "a", newline="") as f:
    w = csv.writer(f)
    if new: w.writerow(cols)
    dm = m["domain_macro"]
    w.writerow([a.id, datetime.date.today().isoformat(), commit, a.track, a.model, a.retriever, a.reranker, a.training,
                a.seed, dm["nDCG@10"], dm["MRR"], dm["R@10"], dm["R@100"], a.latency, a.gpu_hours, a.notes])
print("registered", a.id)
