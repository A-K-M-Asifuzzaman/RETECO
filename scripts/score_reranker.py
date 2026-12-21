"""Score Track 2a questions with a saved reranker; write the reranked run (D) and System E (D fused with the first stage by
equal-weight RRF, k=60). Never reads qrels or gold labels: the input is questions, official conversation_history,
passages and the frozen first-stage candidate run. Works for dev and for unseen test questions.
usage:
  score_reranker.py --data ROOT --split {train,dev,test} --cands DIR --model_dir DIR --out DIR [--domains D ...] [--limit N]
  cands : DIR/track2_recor/<domain>/run_2a_fs_<split>.trec   (frozen Phase 1A first stage on that split)
  out   : OUT/{rerank,E}/track2_recor/<domain>/run_2a_<split>.trec  (official run layout), OUT/scores/<domain>.json.gz,
          OUT/meta_<first domain>.json (timing, pairs, latency)"""
import argparse, gzip, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco import data as D
from reteco.evaluation import read_run, write_run
from reteco.xenc import Encoder

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--split", required=True); ap.add_argument("--cands", required=True)
ap.add_argument("--model_dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--domains", nargs="*")
ap.add_argument("--max_len", type=int, default=512); ap.add_argument("--q_max", type=int, default=64); ap.add_argument("--p_min", type=int, default=256)
ap.add_argument("--k", type=int, default=100); ap.add_argument("--rrf_k", type=int, default=60); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
import torch, transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model_dir)
model = AutoModelForSequenceClassification.from_pretrained(a.model_dir, dtype=torch.float32).to(dev).eval()
E = Encoder(tok, a.max_len, a.q_max, a.p_min); TR = "track2_recor"
doms = a.domains or sorted(os.listdir(f"{a.data}/{TR}"))
meta = {"model_dir": a.model_dir, "split": a.split, "domains": doms, "k": a.k, "rrf_k": a.rrf_k, "max_len": a.max_len, "q_max": a.q_max,
        "p_min": a.p_min, "torch": torch.__version__, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "per_domain": {}}
t_all = time.time()
for dom in doms:
    t0 = time.time()
    ids, tx = D.corpus(a.data, TR, dom); text = dict(zip(ids, tx))
    topics = {t.tid: t for t in D.track2(a.data, dom, a.split, labeled=False)}          # label-free: every turn, no gold
    cand = read_run(f"{a.cands}/{TR}/{dom}/run_2a_fs_{a.split}.trec")
    tids = sorted(cand)[: a.limit or None]
    missing = [t for t in tids if t not in topics]
    assert not missing, f"{dom}: candidate topics without a question: {missing[:3]}"
    rr, fused, scores, pairs = {}, {}, {}, 0
    with torch.no_grad():
        for tid in tids:
            t = topics[tid]; order = sorted(cand[tid], key=cand[tid].get, reverse=True); head = order[: a.k]
            qs = E.query_side(t.query, t.history_text); s = []
            for i in range(0, len(head), 50):
                b = {k: v.to(dev) for k, v in E.batch([E.pair(qs, E.passage(text[d])) for d in head[i:i + 50]]).items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    s += model(**b).logits.squeeze(-1).float().cpu().tolist()
            pairs += len(head); scores[tid] = dict(zip(head, [round(x, 4) for x in s]))
            rr[tid] = [head[i] for i in np.argsort(-np.array(s), kind="stable")] + order[a.k:]
            f = {}
            for lst in (rr[tid], order):
                for r, d in enumerate(lst): f[d] = f.get(d, 0.0) + 1 / (a.rrf_k + 1 + r)
            fused[tid] = sorted(f, key=f.get, reverse=True)
    for name, run in (("rerank", rr), ("E", fused)):
        os.makedirs(f"{a.out}/{name}/{TR}/{dom}", exist_ok=True); write_run(f"{a.out}/{name}/{TR}/{dom}/run_2a_{a.split}.trec", run, f"reteco_{name}")
    os.makedirs(f"{a.out}/scores", exist_ok=True)
    with gzip.open(f"{a.out}/scores/{dom}.json.gz", "wt") as fh: json.dump(scores, fh)
    meta["per_domain"][dom] = {"topics": len(tids), "pairs": pairs, "seconds": round(time.time() - t0, 1)}
    print(dom, meta["per_domain"][dom], flush=True)
n = sum(v["topics"] for v in meta["per_domain"].values())
meta |= {"topics": n, "wall_s": round(time.time() - t_all, 1), "s_per_topic": round((time.time() - t_all) / max(n, 1), 3),
         "peak_mem_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else None}
json.dump(meta, open(f"{a.out}/meta_{doms[0]}.json", "w"), indent=1); print(json.dumps({k: v for k, v in meta.items() if k != "per_domain"}))
