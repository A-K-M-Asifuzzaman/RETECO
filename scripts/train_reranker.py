"""Phase 1B: train one cross-encoder for Track 2a on one held-out fold and score that fold out of fold (TRAIN split only).

Every arm reads the same selection file (scripts/build_arms.py): identical positives, group order, backbone, checkpoint,
steps, batch, optimizer, schedule, seed, input budget and inference depth. Only the 7 negatives per positive differ.
Loss: listwise softmax cross-entropy over (1 positive + 7 negatives). Gradient accumulation over micro-batches is exact
(per-group losses are independent). Inference: rerank the first-stage top-k of every held-out-fold topic; the tail keeps
first-stage order. Writes into <out>/<unit>/: run files, raw scores, train log, meta.json, optional fp16 model, DONE last.
Document ids never reach the model (text only; reteco.xenc guards the query side)."""
import argparse, gzip, json, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco import data as D
from reteco.evaluation import read_run, write_run
from reteco.xenc import Encoder, legacy_pair

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--inputs", required=True, help="dir with negatives/ and first_stage_oof/")
ap.add_argument("--arm", required=True, choices=["A", "B", "C", "zeroshot"]); ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--model", required=True); ap.add_argument("--revision", required=True); ap.add_argument("--rep", default="budget", choices=["budget", "legacy"])
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--micro", type=int, default=8, help="groups per forward pass"); ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--q_max", type=int, default=64); ap.add_argument("--p_min", type=int, default=256); ap.add_argument("--k", type=int, default=100)
ap.add_argument("--seed", type=int, default=20270101); ap.add_argument("--save_model", action="store_true")
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N groups and N held-out topics")
ap.add_argument("--out", required=True); ap.add_argument("--unit", required=True)
a = ap.parse_args()
U = f"{a.out}/{a.unit}"
if os.path.exists(f"{U}/DONE"):
    print("skip, done:", a.unit); sys.exit(0)
os.makedirs(U, exist_ok=True)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
dev = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import transformers
tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
model = AutoModelForSequenceClassification.from_pretrained(a.model, revision=a.revision, num_labels=1).to(dev)
E = Encoder(tok, a.max_len, a.q_max, a.p_min)
TR = "track2_recor"; folds = json.load(open(f"{HERE}/../configs/folds_train_v1.json"))[TR]
topics, text = {}, {}
for dom in sorted(os.listdir(f"{a.data}/{TR}")):
    ids, tx = D.corpus(a.data, TR, dom); text[dom] = dict(zip(ids, tx))
    for t in D.track2(a.data, dom, "train"): topics[(dom, t.tid)] = t
held = sorted(k for k, t in topics.items() if folds[t.domain][t.group] == a.fold)          # --fold -1: final model, no held-out fold
held = held[: a.limit] if a.limit else held
qcache, pcache = {}, {}


def feats(key, doc):
    dom = key[0]; t = topics[key]
    if a.rep == "legacy":
        return legacy_pair(tok, t.query, t.history_text, text[dom][doc], a.max_len)
    if key not in qcache: qcache[key] = E.query_side(t.query, t.history_text)
    if (dom, doc) not in pcache: pcache[(dom, doc)] = E.passage(text[dom][doc])
    return E.pair(qcache[key], pcache[(dom, doc)])


def logits(pairs):
    b = {k: v.to(dev) for k, v in tok.pad(pairs, return_tensors="pt").items()}
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
        return model(**b).logits.squeeze(-1).float()


meta = {"limit": a.limit, "unit": a.unit, "arm": a.arm, "fold": a.fold, "model": a.model, "revision": a.revision, "rep": a.rep, "epochs": a.epochs, "lr": a.lr,
        "bs_groups": a.bs, "micro_groups": a.micro, "max_len": a.max_len, "q_max": a.q_max, "p_min": a.p_min, "k": a.k, "seed": a.seed,
        "torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}
log = open(f"{U}/train_log.jsonl", "w")
if a.arm != "zeroshot":
    rows = [json.loads(l) for l in open(f"{a.inputs}/negatives/arms_2a_{'all' if a.fold == -1 else f'f{a.fold}'}.jsonl")]
    if a.fold == -1: assert len({(r["domain"], r["tid"]) for r in rows}) == len(topics), "final model must see every training topic"
    assert not {(r["domain"], r["tid"]) for r in rows} & {k for k, t in topics.items() if folds[t.domain][t.group] == a.fold}, "held-out topic in training"
    groups = [((r["domain"], r["tid"]), [r["pos"]] + r[a.arm]) for r in rows][: a.limit or None]
    n_neg = len(groups[0][1]) - 1
    rng = random.Random(a.seed)                     # same permutation for every arm: identical positive order
    steps = a.epochs * ((len(groups) + a.bs - 1) // a.bs); warm = max(1, int(0.1 * steps))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    model.train(); t0 = time.time(); step = 0
    for ep in range(a.epochs):
        order = list(range(len(groups))); rng.shuffle(order)
        for i in range(0, len(order), a.bs):
            batch = [groups[j] for j in order[i:i + a.bs]]; tot = 0.0
            for m in range(0, len(batch), a.micro):
                mb = batch[m:m + a.micro]
                lg = logits([feats(k, d) for k, docs in mb for d in docs]).view(len(mb), n_neg + 1)
                loss = torch.nn.functional.cross_entropy(lg, torch.zeros(len(mb), dtype=torch.long, device=dev), reduction="sum") / len(batch)
                scaler.scale(loss).backward(); tot += loss.item()
            scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 25 == 0 or step == steps:
                log.write(json.dumps({"step": step, "loss": round(tot, 4), "grad_norm": round(float(gn), 3), "lr": sched.get_last_lr()[0],
                                      "s": round(time.time() - t0, 1)}) + "\n"); log.flush()
            if step % 100 == 0: print(f"[{a.unit}] step {step}/{steps} loss {tot:.4f} {time.time() - t0:.0f}s", flush=True)
    meta |= {"n_groups": len(groups), "n_neg": n_neg, "steps": steps, "train_s": round(time.time() - t0, 1),
             "train_peak_mem_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else None}
    if a.save_model:
        # fp16 copy of the weights; the live model stays fp32, so inference is identical with or without --save_model
        model.save_pretrained(f"{U}/model", state_dict={k: v.detach().half().cpu() for k, v in model.state_dict().items()}, safe_serialization=True)
        tok.save_pretrained(f"{U}/model")

model.eval(); t0 = time.time(); scores, n_pairs = {}, 0
if dev == "cuda": torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    for dom in sorted({k[0] for k in held}):
        cand = read_run(f"{a.inputs}/first_stage_oof/{TR}/{dom}/run_2a_fs_oof_train.trec"); ranked = {}
        for key in [k for k in held if k[0] == dom]:
            tid = key[1]; order = sorted(cand[tid], key=cand[tid].get, reverse=True); head, tail = order[:a.k], order[a.k:]
            s = []
            for i in range(0, len(head), 50):
                s += logits([feats(key, d) for d in head[i:i + 50]]).cpu().tolist()
            n_pairs += len(head); scores[f"{dom}|{tid}"] = dict(zip(head, [round(x, 4) for x in s]))
            ranked[tid] = [head[i] for i in np.argsort(-np.array(s), kind="stable")] + tail
        os.makedirs(f"{U}/{TR}/{dom}", exist_ok=True); write_run(f"{U}/{TR}/{dom}/run_2a_{a.unit}_train.trec", ranked, a.unit)
meta |= {"held_topics": len(held), "infer_pairs": n_pairs, "infer_s": round(time.time() - t0, 1),
         "infer_peak_mem_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else None}
with gzip.open(f"{U}/scores.json.gz", "wt") as f: json.dump(scores, f)
json.dump(meta, open(f"{U}/meta.json", "w"), indent=1); log.close()
open(f"{U}/DONE", "w").write(str(len(held)))
print(json.dumps(meta), flush=True)
