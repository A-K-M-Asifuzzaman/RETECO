"""BM25 (official implementation, identical scoring) under a-priori fixed query variants; no tuning.

Variants
  1a_clean       : HTML-stripped query
  1b_clean       : HTML-stripped query + "\\n\\nStep: " + step            (official 1b template)
  1b_steponly    : step instruction only
  2a_histq       : turn + previous *questions* only (history answers removed)
  2a_win1        : turn + the immediately preceding Q/A only
Writes top-1000 runs to results/bm25_variants/<track>/<dom>/run_<variant>_<split>.trec
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "external", "RETECO", "starter_kit")]
from official_baseline import OfficialBM25, load_corpus
from reteco.text import clean
from reteco.evaluation import write_run

data, out = sys.argv[1], sys.argv[2]
splits = ("train", "dev")


def t1_topics(d, split):
    ex = [json.loads(l) for l in open(f"{d}/examples_{split}.jsonl")]
    st = [json.loads(l) for l in open(f"{d}/steps_{split}.jsonl")]
    return {"1a_clean": {e["id"]: clean(e["query"]) for e in ex},
            "1b_clean": {s["step_id"]: f"{clean(r['query'])}\n\nStep: {s['step_instruction']}" for r in st for s in r["steps"]},
            "1b_steponly": {s["step_id"]: s["step_instruction"] for r in st for s in r["steps"]}}


def t2_topics(d, split):
    v = {"2a_histq": {}, "2a_win1": {}}
    for c in json.load(open(f"{d}/benchmark_{split}.json")):
        turns = c["turns"]
        for i, t in enumerate(turns):
            if not t["gold_doc_ids"]:
                continue
            q = f"{c['id']}_turn_{t['turn_id']}"
            prev_q = [p["query"] for p in turns[:i]]
            v["2a_histq"][q] = "\n\n".join([t["query"]] + (["Previous questions:\n" + "\n".join(prev_q)] if prev_q else []))
            last = f"Q: {turns[i-1]['query']}\nA: {turns[i-1]['answer']}" if i else ""
            v["2a_win1"][q] = "\n\n".join([t["query"]] + ([f"Conversation History:\n{last}"] if last else []))
    return v


for track, key, make in [("track1_tempo", "id", t1_topics), ("track2_recor", "doc_id", t2_topics)]:
    for dom in sorted(os.listdir(f"{data}/{track}")):
        d, od = f"{data}/{track}/{dom}", f"{out}/{track}/{dom}"
        if os.path.exists(f"{od}/DONE"):
            continue
        os.makedirs(od, exist_ok=True)
        ids, docs = load_corpus(f"{d}/documents.jsonl", key)
        bm = OfficialBM25(docs, ids)
        for split in splits:
            for var, topics in make(d, split).items():
                res = bm.search(list(topics.values()), list(topics.keys()))
                write_run(f"{od}/run_{var}_{split}.trec",
                          {q: sorted(s, key=s.get, reverse=True) for q, s in res.items()}, f"bm25_{var}")
        open(f"{od}/DONE", "w").write("ok")
        print("done", track, dom, flush=True)
