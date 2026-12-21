"""Judge-validation set (golden-case meta-evaluation) on the design fold (train fold 0). Deterministic, rule-based
perturbations of the reference answers, each aimed at specific dimensions:
  REF     reference answer                                   (should score high everywhere)
  TRUNC   first sentence of the reference (>= 3 sentences)   -> completeness
  PREV    the previous turn's reference answer (turn >= 2)   -> relevance, completeness, coherence
  SWAP    reference of another conversation, same domain     -> every dimension
  UNSUP   reference + one sentence from another domain       -> faithfulness, relevance
FACTERR (one false detail injected) needs an LLM and is produced by p2b_generate.py method "facterr".
With --anchors F1,F2,..: write only the anchor systems for those folds instead: REF (reference answer, upper anchor)
and LEAD (first 70 words of the first gold passage, non-generative lower anchor).
usage: p2b_perturb.py --data DIR --out DIR [--fold 0] [--anchors 1,2,3,4]"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.gen import fold_of, load_turns, write_answers  # noqa: E402

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def sents(x: str) -> list[str]:
    return [s for s in SENT.split(x.strip()) if s]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--anchors", default=""); a = ap.parse_args()
    folds = json.load(open(f"{HERE}/../configs/folds_train_v1.json"))
    doms = sorted(os.listdir(f"{a.data}/track2_recor"))
    if a.anchors:
        fs = {int(x) for x in a.anchors.split(",")}
        T = [t for d in doms for t in load_turns(a.data, d, "train") if fold_of(folds, t) in fs]
        write_answers(f"{a.out}/REF/answers.jsonl", [{"tid": t.tid, "domain": t.domain, "answer": t.reference} for t in T])
        write_answers(f"{a.out}/LEAD/answers.jsonl", [{"tid": t.tid, "domain": t.domain, "answer": " ".join(t.passages[0].split()[:70])} for t in T])
        print("anchors", len(T)); return
    T = [t for d in doms for t in load_turns(a.data, d, "train") if fold_of(folds, t) == a.fold]
    by_conv = {}
    for t in T:
        by_conv.setdefault((t.domain, t.conv), {})[t.turn_id] = t
    rows = {k: [] for k in ("REF", "TRUNC", "PREV", "SWAP", "UNSUP")}
    convs = {d: sorted(c for dd, c in by_conv if dd == d) for d in doms}
    for i, t in enumerate(T):
        row = lambda x: {"tid": t.tid, "domain": t.domain, "answer": x}
        rows["REF"].append(row(t.reference))
        s = sents(t.reference)
        if len(s) >= 3:
            rows["TRUNC"].append(row(s[0]))
        prev = by_conv[(t.domain, t.conv)].get(t.turn_id - 1)
        if prev is not None:
            rows["PREV"].append(row(prev.reference))
        cs = convs[t.domain]
        if len(cs) > 1:
            other = by_conv[(t.domain, cs[(cs.index(t.conv) + 1) % len(cs)])]
            rows["SWAP"].append(row(other[min(other)].reference))
        od = doms[(doms.index(t.domain) + 1) % len(doms)]
        pool = [u for u in T if u.domain == od]
        if pool:
            extra = sents(pool[i % len(pool)].reference)
            rows["UNSUP"].append(row(t.reference.strip() + " " + extra[min(1, len(extra) - 1)]))
    for k, r in rows.items():
        write_answers(f"{a.out}/{k}/answers.jsonl", r)
        print(k, len(r))


if __name__ == "__main__":
    main()
