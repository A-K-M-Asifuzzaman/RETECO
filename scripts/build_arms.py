"""Phase 1B negatives for Track 2a: one selection file per held-out fold, arms A / B / C drawn for the same positives.

Pool    : frozen first stage, out of fold, full depth (results/phase1b/first_stage_oof; corrected official history).
Types   : QH  top-30 non-gold of the pool
          NM  pool top-200 non-gold with max cos(BGE(d), BGE(gold)) >= rho, top 30 by similarity;
              rho = p99 of the null, calibrated per (domain, held-out fold) on training-fold gold only
          CTX top non-gold of the turn-only hybrid run (no history), first 30 of its top 50
          SIB gold of other turns of the same conversation that is not gold here
Arm A   : 7 drawn from QH
Arm B   : NM 3, CTX 2, SIB 1, QH 1 (Phase 1A mix), deduplicated, short types filled from QH
Arm C   : for every arm-B negative, one type-blind negative: a uniform draw among ALL non-gold pool documents of the same
          pool-rank bin (typed or not; C may share documents with B), the nearest non-empty bin when that bin is
          exhausted (counted). Outside the pool: a uniform random corpus document outside the pool.
          Excluding typed documents instead is infeasible: near the top of the pool almost every non-gold document is
          typed (first build: C got 870 negatives at ranks 1-10 against B's 5,910). Rank bins below.
Never a negative: a gold id, a document whose text equals a gold document's text (gold twin), an id not in the corpus.
A positive enters training only when all three arms have 7 negatives, so all arms train on identical positives.
Only TRAIN topics of the four training folds are written; held-out-fold and dev topics never appear.
usage: build_arms.py [--seed 20270101]"""
import argparse, collections, glob, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from reteco import data as D
from reteco.evaluation import read_run
from reteco.negatives import calibrate_rho

R, TR, N_NEG = "data/reteco_v1.1", "track2_recor", 7
POOL, CTX = "results/phase1b/first_stage_oof", "results/hybrid"
OUT = "results/phase1b/negatives"
MIX = [("NM", 3), ("CTX", 2), ("SIB", 1), ("QH", 1)]
BINS = [(1, 5), (6, 10), (11, 20), (21, 30), (31, 50), (51, 100), (101, 200), (201, 1000), (1001, 10 ** 9)]
binof = lambda r: next(i for i, (lo, hi) in enumerate(BINS) if lo <= r <= hi)

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=20270101); a = ap.parse_args()
folds = json.load(open("configs/folds_train_v1.json"))[TR]
os.makedirs(OUT, exist_ok=True)
FOLDS_ = [0, 1, 2, 3, 4, "all"]                                                              # "all": final model, nothing held out
outs = {f: open(f"{OUT}/arms_2a_{'all' if f == 'all' else f'f{f}'}.jsonl", "w") for f in FOLDS_}
st = collections.Counter(); rank_hist = {arm: collections.Counter() for arm in "ABC"}; type_count = collections.Counter()
norm = lambda s: " ".join(s.split())
for dom in sorted(os.listdir(f"{R}/{TR}")):
    ids, texts = D.corpus(R, TR, dom); pos = {d: i for i, d in enumerate(ids)}; text = dict(zip(ids, texts))
    by_text = collections.defaultdict(set)
    for d, t in text.items(): by_text[norm(t)].add(d)
    E = np.concatenate([np.load(s) for s in sorted(glob.glob(f"embeddings/bge-base-en-v1.5/{TR}/{dom}/shard_*.npy"))]).astype(np.float32)
    assert len(E) == len(ids), (dom, len(E), len(ids))
    topics = D.track2(R, dom, "train"); pool = read_run(f"{POOL}/{TR}/{dom}/run_2a_fs_oof_train.trec")
    ctx = read_run(f"{CTX}/{TR}/{dom}/run_2a_hyb_train.trec")
    rho = {f: calibrate_rho(E, [[pos[g] for g in t.gold if g in pos] for t in topics if folds[dom][t.group] != f]) for f in FOLDS_}
    conv = collections.defaultdict(set)
    for t in topics: conv[t.group] |= t.gold
    for t in topics:
        gold_in = sorted(g for g in t.gold if g in pos); st["gold_missing_from_corpus"] += len(t.gold) - len(gold_in)
        bad = set(t.gold) | {d for g in gold_in for d in by_text[norm(text[g])]}          # gold + exact-text twins
        st["twin_ids_excluded"] += len(bad - set(t.gold))
        order = sorted(pool.get(t.tid, {}), key=pool[t.tid].get, reverse=True); rank = {d: i + 1 for i, d in enumerate(order)}
        neg = [d for d in order if d not in bad]
        G = E[[pos[g] for g in gold_in]]
        top200 = [d for d in neg if rank[d] <= 200]
        prox = dict(zip(top200, (E[[pos[d] for d in top200]] @ G.T).max(1))) if top200 and len(G) else {}
        qh = neg[:30]
        c_order = sorted(ctx.get(t.tid, {}), key=ctx[t.tid].get, reverse=True)[:50]
        ctx_all = [d for d in c_order if d not in bad and d in pos]
        sib = sorted((conv[t.group] - t.gold) & set(pos) - bad)
        my_fold = folds[dom][t.group]
        for f in FOLDS_:
            if f == my_fold: continue                                                      # held-out topics never train
            nm_all = sorted((d for d, p in prox.items() if p >= rho[f]), key=lambda d: -prox[d])
            typed = {"NM": nm_all[:30], "CTX": ctx_all[:30], "SIB": sib, "QH": qh}
            for p in gold_in:
                rng = np.random.default_rng(int(hashlib.sha256(f"{a.seed}|{dom}|{t.tid}|{p}|{f}".encode()).hexdigest()[:15], 16))
                A = [qh[i] for i in rng.choice(len(qh), min(N_NEG, len(qh)), replace=False)] if qh else []
                B, Bt = [], []
                for typ, k in MIX:
                    cand = [d for d in typed[typ] if d not in B]
                    for i in rng.choice(len(cand), min(k, len(cand)), replace=False) if cand else []:
                        B.append(cand[i]); Bt.append(typ)
                fill = [d for d in qh if d not in B]
                for d in fill[: N_NEG - len(B)]:
                    B.append(d); Bt.append("QH_fill")
                C, fb = [], 0
                for d in B:
                    b = binof(rank.get(d, 10 ** 6))
                    for dist in range(len(BINS)):
                        opts = []
                        for bb in sorted({b - dist, b + dist}):
                            if not 0 <= bb < len(BINS): continue
                            if bb == len(BINS) - 1:                                        # outside the pool: random corpus doc
                                draws = [ids[i] for i in rng.integers(0, len(ids), 64)]
                                opts += [x for x in draws if x not in rank and x not in bad and x not in C]
                            else:
                                lo, hi = BINS[bb]
                                opts += [x for x in order[lo - 1: hi] if x not in bad and x not in C]
                        if opts:
                            C.append(opts[rng.integers(len(opts))]); fb += dist > 0; break
                ok = len(A) == len(B) == len(C) == N_NEG and len(set(A)) == len(set(B)) == len(set(C)) == N_NEG
                st[f"f{f}:positives_seen"] += 1
                if not ok:
                    st[f"f{f}:positives_dropped"] += 1; continue
                assert not (set(A) | set(B) | set(C)) & bad and all(x in pos for x in A + B + C)
                st[f"f{f}:groups"] += 1; st[f"f{f}:C_bin_fallbacks"] += fb
                for arm, L in (("A", A), ("B", B), ("C", C)):
                    for x in L: rank_hist[arm][f"f{f}|{binof(rank.get(x, 10 ** 6))}"] += 1
                for ty in Bt: type_count[f"f{f}|{ty}"] += 1
                tag = lambda x: "NM" if x in nm_all else "CTX" if x in ctx_all else "SIB" if x in sib else "QH" if x in qh else "none"
                outs[f].write(json.dumps({"domain": dom, "tid": t.tid, "group": t.group, "fold": my_fold, "pos": p, "A": A, "B": B,
                                          "B_types": Bt, "C": C, "C_types": [tag(x) for x in C], "A_types": [tag(x) for x in A], "rank": {x: rank.get(x) for x in A + B + C}}) + "\n")
    st[f"rho|{dom}"] = [round(rho[f], 4) for f in range(5)]
    print("built", dom, flush=True)
for o in outs.values(): o.close()
labels = [f"{lo}-{hi}" if hi < 10 ** 9 else ">1000" for lo, hi in BINS]
res = {"seed": a.seed, "n_neg": N_NEG, "mix_B": MIX, "bins": labels, "counts": dict(st),
       "rank_bins": {arm: {f"f{f}": [h[f"f{f}|{i}"] for i in range(len(BINS))] for f in range(5)} for arm, h in rank_hist.items()},
       "B_types": {f"f{f}": {ty: type_count[f"f{f}|{ty}"] for ty in ("NM", "CTX", "SIB", "QH", "QH_fill")} for f in range(5)},
       "sha256": {n: hashlib.sha256(open(f"{OUT}/{n}", "rb").read()).hexdigest() for n in [f"arms_2a_f{f}.jsonl" for f in range(5)] + ["arms_2a_all.jsonl"]}}
json.dump(res, open(f"{OUT}/arms_2a_stats.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "counts"}, indent=0)[:3000])
print({k: v for k, v in st.items() if not k.startswith("rho")})
