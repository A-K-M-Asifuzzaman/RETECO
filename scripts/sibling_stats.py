"""Structural statistics for the 'sibling requirement' hypothesis (train split only).

Track 1: requirement = decomposition step of a query; Track 2: requirement = target turn of a conversation.
Sibling-only gold of requirement r = union(gold of sibling requirements) - gold(r).
"""
import json, os, sys, statistics as st
root, split = sys.argv[1], sys.argv[2]

def summarize(name, rows):
    n = len(rows)
    print(f"{name}: n={n}  "
          f"has_sibling_only_gold={sum(r['sib_only'] > 0 for r in rows) / n:.2%}  "
          f"median|gold|={st.median(r['gold'] for r in rows)}  "
          f"median|sib_only|={st.median(r['sib_only'] for r in rows)}  "
          f"gold_shared_with_sibling={sum(r['shared'] for r in rows) / max(1, sum(r['gold'] for r in rows)):.2%}")

t1, t1q = [], []
for dom in sorted(os.listdir(f"{root}/track1_tempo")):
    d = f"{root}/track1_tempo/{dom}"
    ex = {json.loads(l)["id"]: set(json.loads(l)["gold_ids"]) for l in open(f"{d}/examples_{split}.jsonl")}
    for l in open(f"{d}/steps_{split}.jsonl"):
        r = json.loads(l); steps = [set(s["gold_ids"]) for s in r["steps"]]
        union = set().union(*steps) if steps else set()
        g = ex.get(r["id"], set())
        t1q.append({"steps": len(steps), "q_gold": len(g), "union_eq": union == g, "union_sub": union <= g,
                    "q_gold_in_union": len(g & union) / max(1, len(g))})
        for i, s in enumerate(steps):
            sib = set().union(*(steps[:i] + steps[i + 1:])) if len(steps) > 1 else set()
            t1.append({"gold": len(s), "sib_only": len(sib - s), "shared": len(s & sib)})
summarize("T1 steps", t1)
print(f"T1 queries: n={len(t1q)}  steps>=2={sum(q['steps'] >= 2 for q in t1q) / len(t1q):.2%}  "
      f"1a_gold==union(step gold)={sum(q['union_eq'] for q in t1q) / len(t1q):.2%}  "
      f"union<=1a_gold={sum(q['union_sub'] for q in t1q) / len(t1q):.2%}  "
      f"mean frac of 1a gold covered by steps={st.mean(q['q_gold_in_union'] for q in t1q):.2%}")

t2 = []
for dom in sorted(os.listdir(f"{root}/track2_recor")):
    for c in json.load(open(f"{root}/track2_recor/{dom}/benchmark_{split}.json")):
        turns = [set(t["gold_doc_ids"]) for t in c["turns"]]
        for i, s in enumerate(turns):
            if not s: continue
            prev = set().union(*turns[:i]) if i else set()
            allsib = set().union(*(turns[:i] + turns[i + 1:]))
            t2.append({"gold": len(s), "sib_only": len(allsib - s), "shared": len(s & allsib),
                       "prev_only": len(prev - s), "turn": i + 1})
summarize("T2 turns (all siblings)", t2)
later = [r for r in t2 if r["turn"] > 1]
print(f"T2 turns>=2: n={len(later)}  has_prev_turn_only_gold={sum(r['prev_only'] > 0 for r in later) / len(later):.2%}  "
      f"median|prev_only|={st.median(r['prev_only'] for r in later)}")
