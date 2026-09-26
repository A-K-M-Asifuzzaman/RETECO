"""Profile the RETECO release: counts, lengths, gold stats, and doc-ID leakage checks."""
import json, os, re, sys, statistics as st
from collections import Counter

root = sys.argv[1] if len(sys.argv) > 1 else "data/reteco_v1.1"
med = lambda xs: round(st.median(xs), 1) if xs else 0
out = {"track1": {}, "track2": {}}

t1 = os.path.join(root, "track1_tempo")
for dom in sorted(os.listdir(t1)):
    d = os.path.join(t1, dom)
    ids, lens = [], []
    for ln in open(os.path.join(d, "documents.jsonl")):
        r = json.loads(ln); ids.append(r["id"]); lens.append(len(r["content"].split()))
    pos = {i: k for k, i in enumerate(ids)}
    row = {"docs": len(ids), "doc_words_med": med(lens)}
    for sp in ("train", "dev"):
        ex = [json.loads(l) for l in open(os.path.join(d, f"examples_{sp}.jsonl"))]
        stp = [json.loads(l) for l in open(os.path.join(d, f"steps_{sp}.jsonl"))]
        g = [json.loads(l) for l in open(os.path.join(d, f"guidance_{sp}.jsonl"))]
        # ID leakage probe: are a query's gold docs adjacent in file order / share an id prefix?
        spans = [max(pos[x] for x in e["gold_ids"]) - min(pos[x] for x in e["gold_ids"]) + 1
                 for e in ex if len(e["gold_ids"]) > 1 and all(x in pos for x in e["gold_ids"])]
        row[sp] = {
            "queries": len(ex),
            "q_words_med": med([len(e["query"].split()) for e in ex]),
            "gold_med": med([len(e["gold_ids"]) for e in ex]),
            "steps_kept": sum(len(s["steps"]) for s in stp),
            "plan_steps_total": sum(len(x["query_guidance"].get("retrieval_plan", [])) for x in g),
            "gold_span_in_file_med": med(spans),
            "intent": dict(Counter(x["query_guidance"].get("temporal_intent") for x in g).most_common(4)),
        }
    out["track1"][dom] = row

t2 = os.path.join(root, "track2_recor")
for dom in sorted(os.listdir(t2)):
    d = os.path.join(t2, dom)
    ids = [json.loads(l)["doc_id"] for l in open(os.path.join(d, "documents.jsonl"))]
    row = {"docs": len(ids), "id_pattern": dict(Counter(re.sub(r"\d+", "#", i.split("_ex_")[-1]) for i in ids).most_common(3))}
    for sp in ("train", "dev"):
        convs = json.load(open(os.path.join(d, f"benchmark_{sp}.json")))
        turns = [t for c in convs for t in c["turns"]]
        leak = sum(all(f"_{c['id']}_doc_" in g for g in t["gold_doc_ids"]) for c in convs for t in c["turns"] if t["gold_doc_ids"])
        row[sp] = {"convs": len(convs), "turns": len(turns), "turns_with_gold": sum(bool(t["gold_doc_ids"]) for t in turns),
                   "q_words_med": med([len(t["query"].split()) for t in turns]),
                   "gold_med": med([len(t["gold_doc_ids"]) for t in turns if t["gold_doc_ids"]]),
                   "turns_gold_id_encodes_conv_and_positive": leak,
                   "max_turn": max(t["turn_id"] for t in turns)}
    out["track2"][dom] = row

print(json.dumps(out, indent=1))
