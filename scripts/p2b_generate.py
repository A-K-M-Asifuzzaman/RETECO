"""Phase 2B/2C answer generation with vLLM (greedy, fp16). Runs a list of jobs so several systems share one session.

A job: {"name", "model", "tp", "variant" (prompt id in reteco.gen.VARIANTS), "method" ("plain" | "cite" | "rewrite"),
        "folds" (train folds to cover), "passage_tokens" (evidence cap, budget tokenizer), "max_tokens"}
Optional (Phase 2C): "evidence": a scripts/p2c_evidence.py JSON (path from the repo root) whose top-5 passages replace
the gold passages, or "none" for the closed-book baseline; "revision": pin the generator weights (default: the hub's
current revision); "turns": a JSON list of "domain/turn_id" (path from the repo root) to restrict the run to (pilots).
- plain:   one call, prompt `variant`.
- cite:    the model is asked to put [n] after every sentence; the markers are kept in a side file (internal evidence
           tracking) and stripped from the submitted answer.
- facterr: judge validation only; rewrites the reference answer with one false detail (not a system).
- rewrite: the model first rewrites the current question as a standalone question (from history + question only),
           then answers with both the rewrite and the original question shown.
Writes <out>/<name>/answers.jsonl, raw.jsonl and meta.json.
usage: p2b_generate.py --data DIR --out DIR --jobs JOBS.json [--split train]"""
import argparse, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.gen import SYSTEM, VARIANTS, evidence_tokens, fold_of, load_turns, prompt, with_evidence, write_answers  # noqa: E402

CITE = (" After every sentence, add the number of the passage that supports it in square brackets, for example [2]."
        " Every sentence must be supported by at least one passage.")
REWRITE = ("Rewrite the user's current question as one standalone question that can be understood without the conversation. "
           "Resolve pronouns and references to earlier turns. Output only the rewritten question.")
FACTERR = ("Rewrite the answer below so that exactly one specific factual detail (a number, name, cause, mechanism or "
           "direction of an effect) becomes false, while the rest stays word-for-word identical. The false detail must be "
           "plausible. Output only the rewritten answer.\n\nAnswer:\n")
THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def clean(text: str) -> str:
    return THINK.sub("", text).strip()


def strip_cites(text: str) -> str:
    return re.sub(r"\s*\[\d+(?:\s*[,\u2013-]\s*\d+)*\]", "", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--jobs", required=True)
    ap.add_argument("--split", default="train"); ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--group", type=int, default=-1, help="internal: run one model group in this process")
    a = ap.parse_args()
    jobs = (json.loads(a.jobs) if a.jobs.lstrip().startswith("[")  # inline JSON (notebooks pinned to a commit)
            else json.load(open(a.jobs if os.path.isabs(a.jobs) else f"{HERE}/../{a.jobs}")))
    groups = {}
    for j in jobs:
        groups.setdefault((j["model"], j["tp"]), []).append(j)
    if a.group < 0:  # one subprocess per model so GPU memory is fully released between models
        import subprocess
        from reteco.llm import wipe_cache
        bad = []
        for i, (key, js) in enumerate(groups.items()):
            if subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:], "--group", str(i)]).returncode:
                bad.append({"model": key[0], "jobs": [j["name"] for j in js]})
            wipe_cache()
        os.makedirs(a.out, exist_ok=True)
        json.dump(bad, open(f"{a.out}/failed_models.json", "w"), indent=1)  # a failed candidate is recorded, not fatal
        print("failed model groups:", bad)
        return
    folds = json.load(open(f"{HERE}/../configs/folds_train_v1.json"))
    allt = [t for d in sorted(os.listdir(f"{a.data}/track2_recor")) for t in load_turns(a.data, d, a.split)]
    import vllm
    from huggingface_hub import model_info
    from vllm import SamplingParams
    from reteco.llm import chat_kwargs, fit, make_llm
    for (model, tp), js in [list(groups.items())[a.group]]:
        rev = js[0].get("revision") or model_info(model).sha
        t0 = time.time()
        llm = make_llm(model, rev, tp, a.max_model_len)
        load_s = time.time() - t0
        for j in js:
            turns = [t for t in allt if a.split != "train" or fold_of(folds, t) in j["folds"]]
            if j.get("turns"):
                keep = set(json.load(open(f"{HERE}/../{j['turns']}")))
                turns = [t for t in turns if f"{t.domain}/{t.tid}" in keep]
                assert len(turns) == len(keep), "a listed turn is not in the selected folds"
            if j.get("evidence"):  # 2c: retrieved top-5 (or no passages at all) instead of the gold passages
                ev = ({f"{t.domain}/{t.tid}": [] for t in turns} if j["evidence"] == "none"
                      else json.load(open(f"{HERE}/../{j['evidence']}")))
                turns = with_evidence(a.data, turns, ev)
            sp = SamplingParams(temperature=0.0, max_tokens=j.get("max_tokens", 400))
            ck = chat_kwargs(model)
            cap = j.get("passage_tokens", 24000)
            t1 = time.time(); extra = {}
            tok = llm.get_tokenizer(); limit = a.max_model_len - j.get("max_tokens", 400) - 200  # room for rewrite/cite text
            fitted = [fit(lambda b, t=t: prompt(t, j["variant"], b), cap, tok, limit) for t in turns]
            msgs = [m for m, _ in fitted]; refit = sum(b < cap for _, b in fitted)
            if j["method"] == "facterr":  # judge-validation perturbation: one injected false detail in the reference
                msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": FACTERR + t.reference}] for t in turns]
            if j["method"] == "rewrite":
                rw = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content":
                       f"Conversation so far:\n{t.history.strip() or '(none)'}\n\nCurrent question: {t.query.strip()}\n\n{REWRITE}"}] for t in turns]
                ro = llm.chat(rw, SamplingParams(temperature=0.0, max_tokens=120), **ck)
                rewrites = [clean(o.outputs[0].text).split("\n")[0] for o in ro]
                for m, r in zip(msgs, rewrites):
                    m[1]["content"] = m[1]["content"].replace("\n\nCurrent question: ", f"\n\nCurrent question (standalone form: {r}): ", 1)
                extra["rewrites"] = rewrites
            if j["method"] == "cite":
                for m in msgs:
                    m[1]["content"] += CITE
            outs = llm.chat(msgs, sp, **ck)
            gen_s = time.time() - t1
            raw = [clean(o.outputs[0].text) for o in outs]
            ans = [strip_cites(x) if j["method"] == "cite" else x for x in raw]
            d = f"{a.out}/{j['name']}"; os.makedirs(d, exist_ok=True)
            keep = [i for i, (t, x) in enumerate(zip(turns, ans)) if j["method"] != "facterr" or " ".join(x.split()) != " ".join(t.reference.split())]
            write_answers(f"{d}/answers.jsonl", [{"tid": turns[i].tid, "domain": turns[i].domain, "answer": ans[i]} for i in keep])
            with open(f"{d}/raw.jsonl", "w") as f:
                for i, (t, o, x) in enumerate(zip(turns, outs, raw)):
                    f.write(json.dumps({"turn_id": t.tid, "domain": t.domain, "raw": x, "n_prompt": len(o.prompt_token_ids),
                                        "n_out": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason,
                                        **({"rewrite": extra["rewrites"][i]} if "rewrites" in extra else {})}) + "\n")
            n_prompt = [len(o.prompt_token_ids) for o in outs]
            meta = {**j, "model_revision": rev, "vllm": vllm.__version__, "split": a.split, "n_turns": len(turns),
                    "max_model_len": a.max_model_len, "load_s": round(load_s, 1), "gen_s": round(gen_s, 1),
                    "evidence_capped": sum(evidence_tokens(t) > cap for t in turns), "passage_tokens": cap, "refit_to_context": refit,
                    "prompt_tokens_max": max(n_prompt), "prompt_tokens_mean": round(sum(n_prompt) / len(n_prompt), 1),
                    "out_tokens_mean": round(sum(len(o.outputs[0].token_ids) for o in outs) / len(outs), 1),
                    "hit_max_tokens": sum(o.outputs[0].finish_reason == "length" for o in outs),
                    "empty": sum(not x.strip() for x in ans), "written": len(keep), "system_prompt": SYSTEM, "instruction": VARIANTS[j["variant"]],
                    "decoding": {"temperature": 0.0, "max_tokens": j.get("max_tokens", 400), "enable_thinking": False}}
            json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
            print(j["name"], {k: meta[k] for k in ("n_turns", "gen_s", "out_tokens_mean", "hit_max_tokens", "empty", "evidence_capped")}, flush=True)


if __name__ == "__main__":
    main()
