"""How often the Phase 1A input (longest_first over question+history | passage) cuts the most recent history turn,
and how much passage each representation keeps. TRAIN 2a topics with history, first gold passage. Tokenizers only."""
import json, os, sys
import numpy as np
sys.path.insert(0, "src")
from transformers import AutoTokenizer
from reteco import data as D
from reteco.xenc import Encoder, pack, units
R, TR, res = "data/reteco_v1.1", "track2_recor", {}
for name in ("cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-v2-m3"):
    tok = AutoTokenizer.from_pretrained(name); E = Encoder(tok); s = {"part": 0, "full": 0, "n": 0, "old_p": [], "new_p": [], "dropped_units": 0}
    for dom in sorted(os.listdir(f"{R}/{TR}")):
        ids, tx = D.corpus(R, TR, dom); text = dict(zip(ids, tx))
        for t in D.track2(R, dom, "train"):
            g = sorted(x for x in t.gold if x in text)
            if not t.history_text or not g: continue
            ids_ = lambda s_: tok(s_, add_special_tokens=False)["input_ids"]
            a = ids_(t.query + f"\n\nConversation History:\n{t.history_text}"); p = ids_(text[g[0]])
            last = ids_(units(t.history_text)[-1]); room = 512 - tok.num_special_tokens_to_add(pair=True)
            ka, kp = len(a), len(p)
            while ka + kp > room:                     # longest_first: drop one token from the longer side
                if ka > kp: ka -= 1
                else: kp -= 1
            s["n"] += 1; s["part"] += ka < len(a); s["full"] += ka <= len(a) - len(last); s["old_p"].append(kp)
            qs = E.query_side(t.query, t.history_text)
            sa, sb = pack(qs[0], qs[1], E.hdr, E.passage(text[g[0]]), E.room, E.q_max, E.p_min)
            s["new_p"].append(len(sb)); s["dropped_units"] += len(sa) < len(qs[0][:E.q_max]) + len(E.hdr) + sum(map(len, qs[1]))
    res[name] = {"topics_with_history": s["n"], "legacy_cuts_last_turn_partly": round(s["part"] / s["n"], 3),
                 "legacy_cuts_last_turn_entirely": round(s["full"] / s["n"], 3), "budget_drops_some_history": round(s["dropped_units"] / s["n"], 3),
                 "legacy_passage_tokens_median": float(np.median(s["old_p"])), "budget_passage_tokens_median": float(np.median(s["new_p"])),
                 "legacy_passage_tokens_p10": float(np.percentile(s["old_p"], 10)), "budget_passage_tokens_p10": float(np.percentile(s["new_p"], 10))}
os.makedirs("results/phase1b", exist_ok=True); json.dump(res, open("results/phase1b/truncation_stats.json", "w"), indent=1); print(json.dumps(res, indent=1))
