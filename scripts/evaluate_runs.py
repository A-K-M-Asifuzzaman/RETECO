"""Score a directory of per-domain RETECO run files: <runs>/<track>/<domain>/run_<sub>_<split>.trec"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.evaluation import aggregate, by_turn, per_topic, read_qrels, read_run, temporal_diagnostics

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--runs", required=True)
ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()

import glob, re
res = {}
for track in ("track1_tempo", "track2_recor"):
    found = {re.match(rf"run_(.+)_{a.split}\.trec$", os.path.basename(p)).group(1)
             for p in glob.glob(f"{a.runs}/{track}/*/run_*_{a.split}.trec")}
    for sub in sorted(found):
        per_dom, step_parent, tdiag = {}, {}, collections.defaultdict(list)
        for dom in sorted(os.listdir(f"{a.data}/{track}")):
            rp = f"{a.runs}/{track}/{dom}/run_{sub}_{a.split}.trec"
            if not os.path.exists(rp): continue
            qf = ("qrels_steps_{}.txt" if sub.startswith("1b") else "qrels_{}.txt").format(a.split)
            qrels, run = read_qrels(f"{a.data}/{track}/{dom}/{qf}"), read_run(rp)
            per_dom[dom] = per_topic(qrels, run)
            if sub.startswith("1b"):
                for l in open(f"{a.data}/{track}/{dom}/steps_{a.split}.jsonl"):
                    r = json.loads(l)
                    for s in r["steps"]: step_parent[s["step_id"]] = r["id"]
            if sub.startswith("1a"):
                periods = collections.defaultdict(list)
                for l in open(f"{a.data}/{track}/{dom}/steps_{a.split}.jsonl"):
                    r = json.loads(l); periods[r["id"]] = [set(s["gold_ids"]) for s in r["steps"]]
                top = {q: [d for d, _ in sorted(v.items(), key=lambda x: -x[1])] for q, v in run.items() if q in qrels}
                nd = {q: m["nDCG@10"] for q, m in per_dom[dom].items()}
                tdiag["per_domain"].append((dom, temporal_diagnostics(top, qrels, periods, nd)))
        if not per_dom: continue
        r = aggregate(per_dom, step_parent or None)
        r["per_domain_nDCG@10"] = {d: round(sum(m["nDCG@10"] for m in v.values()) / len(v), 5) for d, v in per_dom.items()}
        if track == "track2_recor": r["by_turn_nDCG@10"] = by_turn(per_dom)
        if tdiag:
            ds = [x for _, x in tdiag["per_domain"]]
            r["temporal_diagnostics_domain_macro"] = {k: round(sum(x[k] for x in ds) / len(ds), 5) for k in ds[0] if k != "n_full_coverage"}
        res[sub] = r
json.dump(res, open(a.out, "w"), indent=1)
for sub, r in res.items():
    print(f"{sub:8s} nDCG@10 domain-macro={r['domain_macro']['nDCG@10']:.4f} topic-macro={r['topic_macro']['nDCG@10']:.4f}"
          + (f" query-macro={r['query_macro']['nDCG@10']:.4f}" if 'query_macro' in r else "")
          + f"  R@100={r['domain_macro']['R@100']:.4f} MRR={r['domain_macro']['MRR']:.4f}")
    if "by_turn_nDCG@10" in r: print("   by turn:", r["by_turn_nDCG@10"])
    if "temporal_diagnostics_domain_macro" in r: print("   temporal:", r["temporal_diagnostics_domain_macro"])
