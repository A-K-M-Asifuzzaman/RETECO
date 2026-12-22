"""Reference-based diagnostics and reference-free factual support for answer files.
- ROUGE-L F1 (rouge-score, stemmed), METEOR (nltk) and BERTScore F1 (roberta-large, rescaled): the official diagnostics,
  computed against the reference answers.
- NLI support (independent of lexical overlap): each answer sentence is a hypothesis; premises are 300-word windows
  (stride 150) of the passages the system was given; a sentence is supported if max P(entailment) >= 0.5 and
  contradicted if max P(contradiction) >= 0.5 while unsupported. Model: DeBERTa-v3-large NLI (MoritzLaurer, pinned).
usage: p2b_metrics.py --data DIR --out DIR --systems name=answers.jsonl ... [--evidence name=ev.json ...] [--no_bertscore]"""
import argparse, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.gen import load_turns, read_answers, with_evidence  # noqa: E402
sys.path.insert(0, HERE)
from p2b_judge import load_systems, resolve  # noqa: E402

NLI, NLI_REV = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def windows(passages: list[str], size: int = 300, stride: int = 150) -> list[str]:
    out = []
    for p in passages:
        w = p.split()
        for s in range(0, max(1, len(w) - size + stride), stride):
            out.append(" ".join(w[s:s + size]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--systems", nargs="+", required=True); ap.add_argument("--evidence", nargs="*", default=[])
    ap.add_argument("--split", default="train"); ap.add_argument("--no_bertscore", action="store_true")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    systems = load_systems(a.systems)
    if not systems:
        sys.exit("no answers to score")  # before any model is loaded
    import nltk, torch
    from rouge_score import rouge_scorer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for r in ("wordnet", "omw-1.4", "punkt", "punkt_tab"):
        nltk.download(r, quiet=True)
    from nltk.translate.meteor_score import meteor_score
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NLI, revision=NLI_REV)
    nli = AutoModelForSequenceClassification.from_pretrained(NLI, revision=NLI_REV).to(dev).eval()
    if dev == "cuda":
        nli = nli.half()
    lab = {v.lower(): k for k, v in nli.config.id2label.items()}
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    evid = {s.split("=", 1)[0]: json.load(open(resolve(s.split("=", 1)[1]))) for s in a.evidence}
    need = {k for v in systems.values() for k in v}
    turns = {(t.domain, t.tid): t for d in sorted({d for d, _ in need}) for t in load_turns(a.data, d, a.split) if (t.domain, t.tid) in need}
    evt = {n: {(t.domain, t.tid): t for t in with_evidence(a.data, list(turns.values()), ev)} for n, ev in evid.items()}
    os.makedirs(a.out, exist_ok=True)
    for name, ans in systems.items():
        t0 = time.time(); keys = sorted(ans)
        refs = [turns[k].reference for k in keys]; hyps = [ans[k] or "." for k in keys]
        bs = [None] * len(keys)
        if not a.no_bertscore:
            from bert_score import score as bscore
            bs = bscore(hyps, refs, lang="en", rescale_with_baseline=True, batch_size=32, device=dev)[2].tolist()
        rows = []
        for i, k in enumerate(keys):
            t = evt[name][k] if name in evt else turns[k]
            sents = [s for s in SENT.split(ans[k].strip()) if len(s.split()) >= 3]
            prem = windows(t.passages)
            sup, con = [], []
            if sents and prem:  # all (window, sentence) pairs of the answer in large batches; max over windows per sentence
                pairs = [(w, si) for si in range(len(sents)) for w in prem]
                pe, pc = [0.0] * len(sents), [0.0] * len(sents)
                for b in range(0, len(pairs), a.batch):
                    chunk = pairs[b:b + a.batch]
                    enc = tok([w for w, _ in chunk], [sents[si] for _, si in chunk], truncation="only_first", max_length=512,
                              padding=True, return_tensors="pt").to(dev)
                    with torch.no_grad():
                        p = torch.softmax(nli(**enc).logits.float(), -1).cpu()
                    for (_, si), e, c in zip(chunk, p[:, lab["entailment"]].tolist(), p[:, lab["contradiction"]].tolist()):
                        pe[si] = max(pe[si], e); pc[si] = max(pc[si], c)
                sup = [e >= 0.5 for e in pe]; con = [c >= 0.5 and e < 0.5 for e, c in zip(pe, pc)]
            rows.append({"turn_id": k[1], "domain": k[0], "rougeL": rs.score(refs[i], ans[k])["rougeL"].fmeasure,
                         "meteor": meteor_score([refs[i].split()], ans[k].split()), "bertscore": bs[i],
                         "nli_support": (sum(sup) / len(sup)) if sents else None, "nli_contradicted": (sum(con) / len(con)) if sents else None,
                         "n_sent": len(sents), "supported": sup, "contradicted": con, "words": len(ans[k].split())})  # flags follow SENT order
        with open(f"{a.out}/{name}.metrics.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    json.dump({"nli_model": NLI, "nli_revision": NLI_REV, "bertscore": "roberta-large, rescale_with_baseline", "windows": [300, 150]},
              open(f"{a.out}/metrics_config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
