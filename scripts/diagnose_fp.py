"""Classify top-10 false positives of a run (train split only; only train qrels are consulted).

sibling      : gold for a sibling requirement of the same need (other step of the query / other turn of the conversation)
other_need   : gold for a different train query/conversation of the same domain
never_gold   : not gold for any train topic (designed near-miss negatives, background, or dev/test gold)
year_mismatch (Track 1 only, proxy): FP doc mentions years, query mentions years, and none lie within +-5 of a query year
"""
import json, os, re, sys, collections
root, runs, split = sys.argv[1], sys.argv[2], "train"
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")

def read_run(p):
    r = collections.defaultdict(list)
    for ln in open(p):
        q, _, d, rank, *_ = ln.split(); r[q].append((int(rank), d))
    return {q: [d for _, d in sorted(v)][:10] for q, v in r.items()}

def years(t): return {int(y) for y in YEAR.findall(t)}

out = {}
for track, sub in [("track1_tempo", "1a"), ("track1_tempo", "1b"), ("track2_recor", "2a_hist")]:
    cnt, n_fp, ymis, ydoc = collections.Counter(), 0, 0, 0
    for dom in sorted(os.listdir(f"{root}/{track}")):
        d = f"{root}/{track}/{dom}"
        gold, sib, need_of = {}, {}, {}
        if track == "track1_tempo":
            qtext = {}
            for l in open(f"{d}/examples_{split}.jsonl"):
                r = json.loads(l); gold[r["id"]] = set(r["gold_ids"]); qtext[r["id"]] = r["query"]
            for l in open(f"{d}/steps_{split}.jsonl"):
                r = json.loads(l); steps = {s["step_id"]: set(s["gold_ids"]) for s in r["steps"]}
                for sid, g in steps.items():
                    gold[sid] = g; qtext[sid] = r["query"]
                    sib[sid] = set().union(*[v for k, v in steps.items() if k != sid] or [set()]) - g
        else:
            for c in json.load(open(f"{d}/benchmark_{split}.json")):
                turns = {f"{c['id']}_turn_{t['turn_id']}": set(t["gold_doc_ids"]) for t in c["turns"] if t["gold_doc_ids"]}
                for tid, g in turns.items():
                    gold[tid] = g; sib[tid] = set().union(*[v for k, v in turns.items() if k != tid] or [set()]) - g
        any_gold = set().union(*gold.values())
        run_p = f"{runs}/{track}/{dom}/run_{sub}_{split}.trec"
        if not os.path.exists(run_p): continue
        run = read_run(run_p)
        need_docs = None
        if sub == "1a":
            texts = {}
        for q, top in run.items():
            if q not in gold: continue
            for doc in top:
                if doc in gold[q]: continue
                n_fp += 1
                if doc in sib.get(q, ()): cnt["sibling"] += 1
                elif doc in any_gold: cnt["other_need"] += 1
                else: cnt["never_gold"] += 1
        if track == "track1_tempo" and sub == "1a":
            ids = {doc for q, top in run.items() if q in gold for doc in top if doc not in gold[q]}
            doc_years = {}
            for l in open(f"{d}/documents.jsonl"):
                r = json.loads(l)
                if r["id"] in ids: doc_years[r["id"]] = years(r["content"])
            for q, top in run.items():
                qy = years(qtext.get(q, ""))
                if q not in gold or not qy: continue
                for doc in top:
                    if doc in gold[q] or not doc_years.get(doc): continue
                    ydoc += 1
                    if not any(abs(a - b) <= 5 for a in qy for b in doc_years[doc]): ymis += 1
    row = {k: round(v / n_fp, 4) for k, v in cnt.items()} | {"n_fp": n_fp}
    if sub == "1a": row["year_mismatch_among_dated_fp_with_dated_query"] = round(ymis / max(1, ydoc), 4) ; row["n_dated_fp"] = ydoc
    out[sub] = row
print(json.dumps(out, indent=1))
