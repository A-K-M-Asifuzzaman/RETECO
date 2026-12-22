"""Score answer files with the local proxy judge (reteco.judge). One vLLM model, all systems, five dimensions each.
Passages shown to the judge are the passages the system was given: gold for 2b; for 2c pass --evidence with a
JSON {"domain/turn_id": [doc ids]} per system (name=path), as written by scripts/p2c_evidence.py.
usage: p2b_judge.py --data DIR --out DIR --judge MODEL --tp N --systems name=answers.jsonl ... [--evidence name=ev.json ...]"""
import argparse, glob, json, math, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.gen import load_turns, read_answers, with_evidence  # noqa: E402
from reteco.judge import DIMENSIONS, judge_messages  # noqa: E402


def resolve(p: str) -> str | None:
    """Kaggle mounts earlier notebooks' outputs under /kaggle/input; accept a glob or a path relative to it.
    Returns None when absent (a candidate that failed to run), and callers skip it with a message."""
    if os.path.exists(p):
        return p
    hits = sorted(glob.glob(p, recursive=True)) or sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True))
    return hits[0] if hits else None


def load_systems(specs: list[str]) -> dict:
    out = {}
    for s in specs:
        name, path = s.split("=", 1); r = resolve(path)
        if r is None:
            print(f"skip {name}: no answers at {path}", flush=True)
        else:
            out[name] = read_answers(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--judge", required=True); ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--revision", default="", help="pin the judge weights (default: the hub's current revision)")
    ap.add_argument("--systems", nargs="+", required=True); ap.add_argument("--evidence", nargs="*", default=[])
    ap.add_argument("--split", default="train"); ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--passage_tokens", type=int, default=24000, help="evidence budget shown to the judge (lower for short-context judges)")
    ap.add_argument("--engine", default="{}", help='extra vLLM engine arguments as JSON, e.g. {"enforce_eager": true}')
    ap.add_argument("--limit", type=int, default=0, help="judge only every k-th turn so that about LIMIT turns remain (load tests)")
    ap.add_argument("--keys", default="", help='JSON list of "domain/turn_id": judge only these turns (pilots)')
    ap.add_argument("--require_all", action="store_true", help="exit before loading the judge unless every system has every --keys turn")
    a = ap.parse_args()
    systems = load_systems(a.systems)
    if a.require_all:  # a judge load costs GPU minutes; do not spend them on an incomplete generation step
        want = [tuple(k.split("/", 1)) for k in json.load(open(resolve(a.keys)))]
        gaps = {n: sum(k not in systems.get(n, {}) for k in want) for n in (s.split("=", 1)[0] for s in a.systems)}
        if any(gaps.values()):
            sys.exit(f"not judging: answers missing {gaps}")
    evid = {s.split("=", 1)[0]: json.load(open(resolve(s.split("=", 1)[1]))) for s in a.evidence}
    need = {k for v in systems.values() for k in v}
    turns = {(t.domain, t.tid): t for d in sorted({d for d, _ in need}) for t in load_turns(a.data, d, a.split) if (t.domain, t.tid) in need}
    import vllm
    from huggingface_hub import model_info
    from vllm import SamplingParams
    from reteco.llm import chat_kwargs, fit, make_llm, wipe_cache
    wipe_cache()  # the previous step's model files
    rev = a.revision or model_info(a.judge).sha
    llm = make_llm(a.judge, rev, a.tp, a.max_model_len, **json.loads(a.engine))
    digit = {str(k): k for k in range(1, 6)}
    sp = SamplingParams(temperature=0.0, max_tokens=3, logprobs=20)
    os.makedirs(a.out, exist_ok=True)
    evt = {n: {(t.domain, t.tid): t for t in with_evidence(a.data, list(turns.values()), ev)} for n, ev in evid.items()}
    # one batch ordered turn -> system -> dimension: all prompts of a turn share the long prefix (history, passages,
    # question, reference) and the five dimension prompts of a response share everything up to the criterion
    t0 = time.time(); msgs, idx = [], []; tok = llm.get_tokenizer(); refit = 0
    allk = sorted({k for v in systems.values() for k in v})
    if a.limit:
        allk = allk[::max(1, len(allk) // a.limit)][:a.limit]
    if a.keys:
        keep = set(json.load(open(resolve(a.keys))))
        allk = [k for k in allk if f"{k[0]}/{k[1]}" in keep]
    for k in allk:
        for name, ans in systems.items():
            if k not in ans:
                continue
            t = evt[name][k] if name in evt else turns[k]  # 2c: the system's own top-5 passages
            for d in DIMENSIONS:
                m, b = fit(lambda bud, t=t, d=d: judge_messages(t, t.passages, ans[k], d, bud), a.passage_tokens, tok, a.max_model_len - 16)
                msgs.append(m); idx.append((name, k, d)); refit += b < a.passage_tokens
    outs = llm.chat(msgs, sp, **chat_kwargs(a.judge))
    wall = time.time() - t0
    res, bad = {n: {} for n in systems}, {n: 0 for n in systems}
    for (name, k, d), o in zip(idx, outs):
        txt = o.outputs[0].text.strip(); m = re.search(r"[1-5]", txt)
        lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        probs = {}
        for l in lp.values():
            s_ = (l.decoded_token or "").strip()
            if s_ in digit:
                probs[digit[s_]] = probs.get(digit[s_], 0.0) + math.exp(l.logprob)
        z = sum(probs.values())
        r = res[name].setdefault(k, {"turn_id": k[1], "domain": k[0], "score": {}, "expected": {}, "p_digits": {}})
        r["score"][d] = int(m.group(0)) if m else None
        r["expected"][d] = sum(s_ * p for s_, p in probs.items()) / z if z > 0 else None
        r["p_digits"][d] = round(z, 4)
        bad[name] += m is None
    for name in systems:
        with open(f"{a.out}/{name}.scores.jsonl", "w") as f:
            for k in sorted(res[name]):
                f.write(json.dumps(res[name][k]) + "\n")
        meta = {"system": name, "judge": a.judge, "judge_revision": rev, "vllm": vllm.__version__, "n": len(res[name]),
                "invalid": bad[name], "engine": json.loads(a.engine), "limit": a.limit, "keys": a.keys, "passage_tokens": a.passage_tokens, "max_model_len": a.max_model_len, "batch_wall_s": round(wall, 1), "refit_to_context_prompts": refit, "batch_prompts": len(msgs),
                "decoding": {"temperature": 0.0, "max_tokens": 3, "logprobs": 20, "enable_thinking": False}}
        json.dump(meta, open(f"{a.out}/{name}.meta.json", "w"), indent=1)
        print(meta, flush=True)

if __name__ == "__main__":
    main()
