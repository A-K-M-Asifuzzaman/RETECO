"""Phase 2C evidence boundary: the top-k passages of a frozen Track 2a ranking, per turn (CPU only, no model).

Reads one TREC run per domain, orders each topic as the official scorer does (score descending, ties by document id
descending), and writes
  <out>/<name>_top5.json    {"domain/turn_id": [doc ids in rank order]}   (generation input; ids are never prompt text)
  <out>/<name>_strata.json  {"domain/turn_id": {"gold_in_top5", "n_gold", "stratum": none|partial|all}}  (analysis only)
Gold ids are used only for the strata file, which no model ever reads.
usage: p2c_evidence.py --data DIR --runs 'results/phase1c/runs/rerank+fs/track2_recor/{domain}/run_2a_rerank_fs_oof_train.trec'
                       --split train --name train_oof --out results/phase2c/evidence"""
import argparse, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.gen import load_turns  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--split", default="train")
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    top, strata = {}, {}
    for d in sorted(os.listdir(f"{a.data}/track2_recor")):
        run = collections.defaultdict(dict)
        for ln in open(a.runs.format(domain=d)):
            q, _, doc, _, sc, _ = ln.split()
            run[q].setdefault(doc, float(sc))  # the scorer keeps a document's first occurrence
        for t in load_turns(a.data, d, a.split):
            ranked = sorted(run[t.tid].items(), key=lambda x: (x[1], x[0]), reverse=True)
            assert len(ranked) >= a.k, f"{d}/{t.tid}: only {len(ranked)} retrieved"
            key = f"{d}/{t.tid}"; top[key] = [doc for doc, _ in ranked[:a.k]]
            hit = len(set(top[key]) & set(t.doc_ids)); full = min(len(t.doc_ids), a.k)
            strata[key] = {"gold_in_top5": hit, "n_gold": len(t.doc_ids), "stratum": "none" if hit == 0 else "all" if hit >= full else "partial"}
    os.makedirs(a.out, exist_ok=True)
    json.dump(top, open(f"{a.out}/{a.name}_top{a.k}.json", "w"), indent=0, sort_keys=True)
    json.dump(strata, open(f"{a.out}/{a.name}_strata.json", "w"), indent=0, sort_keys=True)
    c = collections.Counter(s["stratum"] for s in strata.values())
    print(len(top), "turns;", dict(c))


if __name__ == "__main__":
    main()
