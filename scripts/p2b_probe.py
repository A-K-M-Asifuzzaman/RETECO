"""Phase 2B feasibility probe (Kaggle T4 x2): can each candidate generator load and produce sane answers in fp16 under
vLLM, and how fast? Uses 16 design-fold (train fold 0) turns, prompt P0, greedy decoding. No quality metric is
computed here: the probe only decides which candidates are runnable.
usage: p2b_probe.py --data DIR --out DIR [--models m1,m2]"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")

# model -> tensor-parallel size (fp16 weights must fit in 16 GB per T4 with room for the KV cache)
CANDIDATES = {
    "Qwen/Qwen3-4B-Instruct-2507": 1, "Qwen/Qwen3.5-4B": 1, "Qwen/Qwen3.5-9B": 2, "google/gemma-4-E4B-it": 1,
    "google/gemma-4-12B-it": 2, "mistralai/Ministral-3-8B-Instruct-2512-BF16": 2, "ibm-granite/granite-4.2-8b": 2,
    "allenai/Olmo-3-7B-Instruct": 2, "microsoft/Phi-4-mini-instruct": 1,
}

CHILD = r'''
import json, sys, time, os
sys.path.insert(0, sys.argv[4])
from vllm import LLM, SamplingParams
model, tp, msgs_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
msgs = json.load(open(msgs_path))
t0 = time.time()
kw = dict(model=model, dtype="float16", tensor_parallel_size=tp, max_model_len=16384, gpu_memory_utilization=0.88, seed=0)
try:
    llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
except Exception:
    llm = LLM(**kw)
load = time.time() - t0
sp = SamplingParams(temperature=0.0, max_tokens=300)
t1 = time.time()
outs = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False})
gen = time.time() - t1
res = [{"text": o.outputs[0].text, "n_prompt": len(o.prompt_token_ids), "n_out": len(o.outputs[0].token_ids),
        "finish": o.outputs[0].finish_reason} for o in outs]
print("RESULT" + json.dumps({"load_s": round(load, 1), "gen_s": round(gen, 2), "outputs": res}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--models", default="")
    a = ap.parse_args()
    from reteco.gen import load_turns, prompt, fold_of
    folds = json.load(open(f"{HERE}/../configs/folds_train_v1.json"))
    turns = [t for d in sorted(os.listdir(f"{a.data}/track2_recor")) for t in load_turns(a.data, d, "train") if fold_of(folds, t) == 0]
    pick = sorted(turns, key=lambda t: (t.turn_id, t.tid))  # deterministic mix: first turns and later turns
    pick = pick[::max(1, len(pick) // 16)][:16]
    os.makedirs(a.out, exist_ok=True)
    mp = f"{a.out}/probe_messages.json"; json.dump([prompt(t, "P0", 9000) for t in pick], open(mp, "w"))
    json.dump([{"tid": t.tid, "domain": t.domain, "turn_id": t.turn_id} for t in pick], open(f"{a.out}/probe_turns.json", "w"))
    import vllm, torch
    env = {"vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    print(env, flush=True)
    cand = {m: CANDIDATES[m] for m in (a.models.split(",") if a.models else CANDIDATES)}
    report = {"env": env, "models": {}}
    for m, tp in cand.items():
        t0 = time.time()
        p = subprocess.run([sys.executable, "-c", CHILD, m, str(tp), mp, f"{HERE}/../src"], capture_output=True, text=True, timeout=2400)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
        r = json.loads(line[-1][6:]) if line else {"error": (p.stderr or p.stdout)[-2500:]}
        r.update(model=m, tp=tp, wall_s=round(time.time() - t0, 1))
        if "outputs" in r:
            o = r["outputs"]
            r["summary"] = {"empty": sum(not x["text"].strip() for x in o), "hit_max": sum(x["finish"] == "length" for x in o),
                            "mean_out_tokens": sum(x["n_out"] for x in o) / len(o), "out_tok_per_s": round(sum(x["n_out"] for x in o) / r["gen_s"], 1),
                            "think_tags": sum("<think>" in x["text"] for x in o)}
        report["models"][m] = r
        print(m, json.dumps(r.get("summary") or r.get("error", "")[-600:]), flush=True)
        json.dump(report, open(f"{a.out}/probe_report.json", "w"), indent=1)
        subprocess.run("rm -rf /root/.cache/huggingface/hub/models--*", shell=True)  # keep disk free


if __name__ == "__main__":
    main()
