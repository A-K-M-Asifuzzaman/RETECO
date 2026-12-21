"""Score answer files with the local proxy judge (reteco.judge). One vLLM model, all systems, five dimensions each.
Passages shown to the judge are the passages the system was given: gold for 2b; for 2c pass --evidence with a
JSON {turn_id: [doc ids]} per system (name=path).
usage: p2b_judge.py --data DIR --out DIR --judge MODEL --tp N --systems name=answers.jsonl ... [--evidence name=ev.json ...]"""
import argparse, glob, json, math, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.gen import attach, load_turns, read_answers  # noqa: E402
from reteco.judge import DIMENSIONS, judge_messages  # noqa: E402


def resolve(p: str) -> str:
    """Kaggle mounts earlier notebooks' outputs under /kaggle/input; accept a glob or a path relative to it."""
    if os.path.exists(p):
        return p
    hits = sorted(glob.glob(p, recursive=True)) or sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True))
    assert hits, f"not found: {p}"
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--judge", required=True); ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--systems", nargs="+", required=True); ap.add_argument("--evidence", nargs="*", default=[])
    ap.add_argument("--split", default="train"); ap.add_argument("--max_model_len", type=int, default=24576)
    a = ap.parse_args()
    systems = {s.split("=", 1)[0]: read_answers(resolve(s.split("=", 1)[1])) for s in a.systems}
    evid = {s.split("=", 1)[0]: json.load(open(resolve(s.split("=", 1)[1]))) for s in a.evidence}
    need = {k for v in systems.values() for k in v}
    turns = {(t.domain, t.tid): t for d in sorted({d for d, _ in need}) for t in load_turns(a.data, d, a.split) if (t.domain, t.tid) in need}
    import vllm
    from huggingface_hub import model_info
    from vllm import LLM, SamplingParams
    rev = model_info(a.judge).sha
    kw = dict(model=a.judge, revision=rev, dtype="float16", tensor_parallel_size=a.tp, max_model_len=a.max_model_len,
              gpu_memory_utilization=0.90, seed=0, enable_prefix_caching=True)
    try:
        llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
    except Exception:
        llm = LLM(**kw)
    tok = llm.get_tokenizer()
    digit = {str(k): k for k in range(1, 6)}
    sp = SamplingParams(temperature=0.0, max_tokens=3, logprobs=20)
    os.makedirs(a.out, exist_ok=True)
    for name, ans in systems.items():
        t0 = time.time(); keys = sorted(ans); msgs, idx = [], []
        for k in keys:
            t = turns[k]
            if name in evid:  # 2c: the system's own top-5 passages
                from copy import copy
                t = copy(t); t.doc_ids = evid[name][t.tid]; attach(a.data, t.domain, [t])
            for d in DIMENSIONS:
                msgs.append(judge_messages(t, t.passages, ans[k], d)); idx.append((k, d))
        outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})
        res, bad = {}, 0
        for (k, d), o in zip(idx, outs):
            txt = o.outputs[0].text.strip(); m = re.search(r"[1-5]", txt)
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            probs = {}
            for tid_, l in lp.items():
                s = (l.decoded_token or "").strip()
                if s in digit:
                    probs[digit[s]] = probs.get(digit[s], 0.0) + math.exp(l.logprob)
            z = sum(probs.values())
            r = res.setdefault(k, {"turn_id": k[1], "domain": k[0], "score": {}, "expected": {}, "p_digits": {}})
            r["score"][d] = int(m.group(0)) if m else None
            r["expected"][d] = sum(s * p for s, p in probs.items()) / z if z > 0 else None
            r["p_digits"][d] = round(z, 4)
            bad += m is None
        with open(f"{a.out}/{name}.scores.jsonl", "w") as f:
            for k in keys:
                f.write(json.dumps(res[k]) + "\n")
        meta = {"system": name, "judge": a.judge, "judge_revision": rev, "vllm": vllm.__version__, "n": len(keys),
                "invalid": bad, "wall_s": round(time.time() - t0, 1), "decoding": {"temperature": 0.0, "max_tokens": 3, "enable_thinking": False}}
        json.dump(meta, open(f"{a.out}/{name}.meta.json", "w"), indent=1)
        print(meta, flush=True)


if __name__ == "__main__":
    main()
