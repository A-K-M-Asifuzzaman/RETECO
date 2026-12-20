"""Retrieve with a-priori fixed query views (Phase 1A), BM25 or dense over cached corpus embeddings.
Writes <out>/<track>/<domain>/run_<view>_<split>.trec. A view that renders several queries is RRF-fused (k=60).

  1a_clean query | 1a_time +anchors/signals | 1a_plan +plan actions | 1a_mq fuse{query, query+action_i}
  1b_clean query+step | 1b_stepfirst step+query | 1b_step step only
  2a_hist turn+history | 2a_recent turn+history, newest first
  *_official: raw starter-kit query strings with official scores (BM25 reproduction check)"""
import argparse, collections, glob, json, multiprocessing as mp, os, resource, sys, time
from dataclasses import replace
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f"{HERE}/../src"]
from reteco import data as D
from reteco.evaluation import write_run

VIEWS = {"1a_clean": lambda t: ["query"], "1a_time": lambda t: ["query_time"], "1a_plan": lambda t: ["query_plan"],
         "1a_mq": lambda t: ["query"] + [f"action:{i}" for i in range(len(t.plan))],
         "1b_clean": lambda t: ["query_step"], "1b_stepfirst": lambda t: ["step_first"], "1b_step": lambda t: ["step"],
         "2a_hist": lambda t: ["history"], "2a_recent": lambda t: ["history_recent"]}


def texts_for(t, view):
    return [D.render(replace(t, step=t.plan[int(m[7:])]), "query_step") if m.startswith("action:") else D.render(t, m)
            for m in VIEWS[view](t)]


def fuse(lists, k=60, depth=1000):
    if len(lists) == 1:
        return lists[0]
    s = collections.defaultdict(float)
    for l in lists:
        for r, d in enumerate(l):
            s[d] += 1 / (k + r + 1)
    return sorted(s, key=s.get, reverse=True)[:depth]


def topics_of(a, track, dom, split, view):
    return D.track1(a.data, dom, split, steps=view.startswith("1b")) if track == "track1_tempo" else D.track2(a.data, dom, split)


def run_domain(job):
    a, track, dom = job
    t0 = time.time(); views = [v for v in a.views if v.startswith("1") == (track == "track1_tempo")]
    od = f"{a.out}/{track}/{dom}"; os.makedirs(od, exist_ok=True)
    ids, texts = D.corpus(a.data, track, dom)
    stat = {"docs": len(ids)}
    if a.retriever == "bm25":
        from reteco.retrieval.bm25 import BM25, analyzer
        ix = BM25(texts, analyzer(), f"{a.index}/{track}/{dom}"); stat["index_s"] = round(time.time() - t0, 1)
        search = lambda qs: [[ids[j] for j in ix.search(q)[0]] for q in qs]
        if a.official:
            sys.path.append(f"{HERE}/../external/RETECO/starter_kit")
            import official_baseline as ob
            subs = {"1a": ob.topics_1a, "1b": ob.topics_1b} if track == "track1_tempo" else {"2a": ob.topics_2a, "2a_hist": ob.topics_2a_hist}
            for sub, f in subs.items():
                for split in a.splits:
                    qs, qids, _ = f(f"{a.data}/{track}/{dom}", split)
                    with open(f"{od}/run_{sub}_{split}.trec", "w") as fh:
                        for q, x in zip(qids, qs):
                            for r, (j, s) in enumerate(zip(*ix.search(x, 100)), 1):
                                fh.write(f"{q}\tQ0\t{ids[j]}\t{r}\t{s:.6f}\tbm25\n")
    else:
        from reteco.retrieval import dense
        E = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{a.emb}/{track}/{dom}/shard_*.npy"))])
        assert len(E) == len(ids), (dom, len(E), len(ids))
        search = lambda qs: [[ids[j] for j in r] for r in dense.search(dense.encode_queries(MODEL, a.model, qs), E, 1000, a.device)[0]]
    del texts
    for view in views:
        for split in a.splits:
            ts = topics_of(a, track, dom, split, view)
            q = [texts_for(t, view) for t in ts]; hits = iter(search([x for l in q for x in l]))
            write_run(f"{od}/run_{view}_{split}.trec", {t.tid: fuse([next(hits) for _ in l]) for t, l in zip(ts, q)}, a.retriever)
    stat |= {"total_s": round(time.time() - t0, 1), "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)}
    print(track, dom, stat, flush=True)
    return f"{track}/{dom}", stat


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/reteco_v1.1"); ap.add_argument("--out", required=True)
    ap.add_argument("--retriever", choices=["bm25", "dense"], required=True)
    ap.add_argument("--views", nargs="*", default=list(VIEWS)); ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--official", action="store_true"); ap.add_argument("--index", default="indexes/bm25")
    ap.add_argument("--emb", default="embeddings/bge-base-en-v1.5"); ap.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--device", default="mps"); ap.add_argument("--domains", nargs="*"); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(); t0 = time.time()
    jobs = [(a, tr, d) for tr in ("track1_tempo", "track2_recor") for d in sorted(os.listdir(f"{a.data}/{tr}")) if not a.domains or d in a.domains]
    jobs.sort(key=lambda j: -os.path.getsize(f"{a.data}/{j[1]}/{j[2]}/documents.jsonl"))      # largest first: balanced workers
    if a.retriever == "bm25":
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as p:
            st = dict(p.imap_unordered(run_domain, jobs, chunksize=1))
    else:
        from reteco.retrieval import dense
        MODEL = dense.load(a.model, a.device); st = dict(map(run_domain, jobs))
    json.dump({"args": vars(a), "wall_s": round(time.time() - t0, 1), "domains": st}, open(f"{a.out}/meta.json", "w"), indent=1)
    print("wall", round(time.time() - t0, 1), "max worker RSS GB", max(s["peak_rss_gb"] for s in st.values()))
