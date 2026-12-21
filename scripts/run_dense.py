"""Stage B: dense retrieval for all domains and a-priori fixed query views; writes top-1000 runs in the
standard layout <out>/<track>/<domain>/run_<view>_<split>.trec (strictly decreasing scores)."""
import argparse, os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco import data as D
from reteco.evaluation import write_run
from reteco.retrieval import dense

VIEWS = {"track1_tempo": {"1a": ("query", False), "1b": ("query_step", True)},
         "track2_recor": {"2a": ("query", None), "2a_hist": ("history", None), "2a_histq": ("history_questions", None)}}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--emb", required=True, help="where corpus embedding shards go (outside git)")
ap.add_argument("--device", default="cuda"); ap.add_argument("--domains", nargs="*"); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--max_len", type=int, default=512); ap.add_argument("--splits", nargs="+", default=["train", "dev"])
ap.add_argument("--deadline", type=float, default=0, help="unix time; stop cleanly before starting a domain after it")
a = ap.parse_args()

model = dense.load(a.model, a.device, a.max_len)
tag = a.model.split("/")[-1]
timing = {}
for track, views in VIEWS.items():
    for dom in sorted(os.listdir(f"{a.data}/{track}")):
        if a.domains and dom not in a.domains:
            continue
        od = f"{a.out}/{track}/{dom}"
        if os.path.exists(f"{od}/DONE"):
            continue
        if a.deadline and time.time() > a.deadline:
            print("deadline reached; stopping cleanly (resume in the next version)", flush=True); sys.exit(0)
        os.makedirs(od, exist_ok=True)
        ids, texts = D.corpus(a.data, track, dom)
        t0 = time.time()
        emb = dense.encode_corpus(model, a.model, texts, f"{a.emb}/{tag}/{track}/{dom}", bs=a.bs)
        t_enc = time.time() - t0
        for split in a.splits:
            for view, (mode, steps) in views.items():
                topics = D.track1(a.data, dom, split, steps=steps) if track == "track1_tempo" else D.track2(a.data, dom, split)
                t1 = time.time()
                qv = dense.encode_queries(model, a.model, [D.render(t, mode) for t in topics])
                idx, _ = dense.search(qv, emb, 1000, a.device)
                timing[f"{track}/{dom}/{view}/{split}"] = {"n": len(topics), "query_s": round(time.time() - t1, 2)}
                write_run(f"{od}/run_{view}_{split}.trec", {t.tid: [ids[j] for j in row] for t, row in zip(topics, idx)}, tag)
        timing[f"{track}/{dom}/encode"] = {"docs": len(ids), "seconds": round(t_enc, 1)}
        open(f"{od}/DONE", "w").write("ok")
        print("done", track, dom, f"encode {t_enc:.0f}s", flush=True)
        json.dump(timing, open(f"{a.out}/timing_{tag}.json", "w"), indent=1)
