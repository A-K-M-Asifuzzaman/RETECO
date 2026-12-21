"""Rerank the top-K of a candidate run with a cross-encoder; documents below K keep their candidate order.
Writes <out>/<track>/<dom>/run_<view>_<split>.trec with strictly decreasing scores."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco import data as D
from reteco.evaluation import read_run, write_run
from reteco import rerank as R

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--cands", required=True, help="candidate run dir")
ap.add_argument("--cand_view", required=True); ap.add_argument("--view", required=True, help="output view name")
ap.add_argument("--mode", required=True, help="query rendering, see reteco.data.render")
ap.add_argument("--model", required=True); ap.add_argument("--revision", default=None); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=100); ap.add_argument("--device", default="cuda"); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--domains", nargs="*"); ap.add_argument("--splits", nargs="+", default=["train", "dev"])
a = ap.parse_args()
m = R.load(a.model, a.device, revision=a.revision)
track = "track1_tempo" if a.cand_view.startswith("1") else "track2_recor"
timing = {}
for dom in sorted(os.listdir(f"{a.data}/{track}")):
    if a.domains and dom not in a.domains: continue
    ids, texts = D.corpus(a.data, track, dom); text = dict(zip(ids, texts))
    for split in a.splits:
        cp = f"{a.cands}/{track}/{dom}/run_{a.cand_view}_{split}.trec"
        op = f"{a.out}/{track}/{dom}/run_{a.view}_{split}.trec"
        if not os.path.exists(cp) or os.path.exists(op): continue
        cand = read_run(cp)
        if track == "track1_tempo":
            topics = D.track1(a.data, dom, split, steps=a.cand_view.startswith("1b"))
        else:
            topics = D.track2(a.data, dom, split)
        t0, ranked, raw = time.time(), {}, {}
        for t in topics:
            order = sorted(cand.get(t.tid, {}), key=cand[t.tid].get, reverse=True)
            head, tail = order[: a.k], order[a.k:]
            s = R.rerank(m, D.render(t, a.mode), [text[d] for d in head], a.bs)
            raw[t.tid] = {d: round(float(x), 5) for d, x in zip(head, s)}
            ranked[t.tid] = [head[i] for i in (-s).argsort(kind="stable")] + tail
        os.makedirs(os.path.dirname(op), exist_ok=True)
        json.dump(raw, open(op.replace("run_", "scores_").replace(".trec", ".json"), "w"))   # for score fusion
        write_run(op, ranked, a.model.split("/")[-1])
        timing[f"{dom}/{split}"] = {"topics": len(topics), "seconds": round(time.time() - t0, 1),
                                    "ms_per_topic": round(1000 * (time.time() - t0) / max(1, len(topics)), 1)}
        print(dom, split, timing[f"{dom}/{split}"], flush=True)
os.makedirs(a.out, exist_ok=True)
json.dump(timing, open(f"{a.out}/timing_{a.view}_{os.getpid()}.json", "w"), indent=1)
