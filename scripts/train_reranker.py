"""Train a cross-encoder reranker on mined negatives (TRAIN folds only) and evaluate out-of-fold.

Arms (equal negative budget n per positive):
  std   : QH only
  typed : constraint-typed mixture (NM / TEMP / SIB / CTX / QH / RND), empty types fall back to QH
Loss: listwise softmax CE over (1 positive + n negatives) groups (LCE). Out-of-fold evaluation reranks the
first-stage top-K of held-out-fold topics; writes run files + a metrics JSON.
"""
import argparse, json, os, random, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco import data as D
from reteco.evaluation import per_topic, read_qrels, read_run, write_run

MIX = {"1b": {"NM": 3, "TEMP": 1, "SIB": 1, "QH": 1, "RND": 1},
       "2a": {"NM": 3, "CTX": 2, "SIB": 1, "QH": 1},
       "1a": {"NM": 4, "TEMP": 2, "QH": 1}}
MODE = {"1a": "query", "1b": "query_step", "2a": "history"}
VIEW = {"1a": "1a_hyb", "1b": "1b_hyb", "2a": "2a_hist_hyb"}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--negs", required=True); ap.add_argument("--cands", required=True)
ap.add_argument("--sub", required=True, choices=list(MIX)); ap.add_argument("--arm", required=True, choices=["std", "typed", "zeroshot"])
ap.add_argument("--fold", type=int, required=True); ap.add_argument("--folds", default="configs/folds_train_v1.json")
ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2"); ap.add_argument("--n_neg", type=int, default=7)
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--max_len", type=int, default=384); ap.add_argument("--k", type=int, default=100)
ap.add_argument("--seed", type=int, default=20270101); ap.add_argument("--device", default="mps"); ap.add_argument("--out", required=True)
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
track = "track1_tempo" if a.sub.startswith("1") else "track2_recor"
folds = json.load(open(a.folds))[track]
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1).to(a.device)

texts, topics = {}, {}
for dom in sorted(os.listdir(f"{a.data}/{track}")):
    ids, tx = D.corpus(a.data, track, dom); texts[dom] = dict(zip(ids, tx))
    ts = D.track1(a.data, dom, "train", steps=(a.sub == "1b")) if track == "track1_tempo" else D.track2(a.data, dom, "train")
    for t in ts: topics[(dom, t.tid)] = t
held = {k for k, t in topics.items() if folds[t.domain][t.group] == a.fold}
rng = random.Random(a.seed)

def batches_of(pairs_groups):
    for i in range(0, len(pairs_groups), a.bs):
        yield pairs_groups[i:i + a.bs]

def score(pairs):
    enc = tok([q for q, _ in pairs], [d for _, d in pairs], truncation="longest_first", max_length=a.max_len,
              padding=True, return_tensors="pt").to(a.device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=a.device == "cuda"):
        return model(**enc).logits.squeeze(-1)

t_train = 0.0
if a.arm != "zeroshot":
    groups = []
    for l in open(a.negs):
        r = json.loads(l)
        if r["sub"] != a.sub or (r["domain"], r["tid"]) in held: continue
        t = topics[(r["domain"], r["tid"])]; q = D.render(t, MODE[a.sub]); neg = r["neg"]
        for p in r["gold"]:
            if p not in texts[t.domain]: continue
            if a.arm == "std":
                chosen = rng.sample(neg["QH"], min(a.n_neg, len(neg["QH"])))
            else:
                chosen = []
                for typ, c in MIX[a.sub].items():
                    pool = [d for d in neg.get(typ, []) if d not in chosen]
                    chosen += rng.sample(pool, min(c, len(pool)))
                fill = [d for d in neg["QH"] if d not in chosen]
                chosen += fill[: a.n_neg - len(chosen)]
            if len(chosen) < a.n_neg: continue
            groups.append((q, [texts[t.domain][p]] + [texts[t.domain][d] for d in chosen[: a.n_neg]]))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    steps = a.epochs * ((len(groups) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, 0.1 * steps)) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler("cuda", enabled=a.device == "cuda")
    model.train(); t0 = time.time(); step = 0
    for ep in range(a.epochs):
        rng.shuffle(groups)
        for b in batches_of(groups):
            pairs = [(q, d) for q, docs in b for d in docs]
            logits = score(pairs).float().view(len(b), a.n_neg + 1)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long, device=a.device))
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(); step += 1
            if step % 50 == 0: print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    t_train = time.time() - t0
    print(f"trained on {len(groups)} groups in {t_train:.0f}s", flush=True)

model.eval(); t0 = time.time(); per_dom = {}
with torch.no_grad():
    for dom in sorted(texts):
        cp = f"{a.cands}/{track}/{dom}/run_{VIEW[a.sub]}_train.trec"
        cand = read_run(cp); ranked = {}
        for (d, tid) in [k for k in held if k[0] == dom]:
            t = topics[(d, tid)]; order = sorted(cand.get(tid, {}), key=cand[tid].get, reverse=True)
            head, tail = order[: a.k], order[a.k:]
            q = D.render(t, MODE[a.sub]); s = []
            for i in range(0, len(head), 32):
                s += score([(q, texts[dom][x]) for x in head[i:i + 32]]).float().cpu().tolist()
            ranked[tid] = [head[i] for i in np.argsort(-np.array(s), kind="stable")] + tail
        if not ranked: continue
        od = f"{a.out}/{track}/{dom}"; os.makedirs(od, exist_ok=True)
        write_run(f"{od}/run_{a.sub}_{a.arm}_f{a.fold}_train.trec", ranked, f"{a.arm}_f{a.fold}")
        qf = "qrels_steps_train.txt" if a.sub == "1b" else "qrels_train.txt"
        q = read_qrels(f"{a.data}/{track}/{dom}/{qf}")
        m = per_topic({t: q[t] for t in ranked}, {t: {d: -i for i, d in enumerate(r)} for t, r in ranked.items()})
        per_dom[dom] = {t: v["nDCG@10"] for t, v in m.items()}
dm = float(np.mean([np.mean(list(v.values())) for v in per_dom.values()]))
res = {"sub": a.sub, "arm": a.arm, "fold": a.fold, "model": a.model, "n_neg": a.n_neg, "epochs": a.epochs, "lr": a.lr,
       "seed": a.seed, "train_s": round(t_train), "infer_s": round(time.time() - t0), "oof_nDCG@10_domain_macro": round(dm, 4),
       "n_topics": sum(len(v) for v in per_dom.values()), "per_topic": {f"{d}|{t}": s for d, v in per_dom.items() for t, s in v.items()}}
json.dump(res, open(f"{a.out}/metrics_{a.sub}_{a.arm}_f{a.fold}.json", "w"))
print(json.dumps({k: v for k, v in res.items() if k != "per_topic"}), flush=True)
