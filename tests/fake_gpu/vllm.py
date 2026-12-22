"""Stand-in for vLLM in tests/pilot_smoke.py: canned answers and digits, no model. Logs every engine and prompt it gets.
FAKE_MODE: ok | gen_crash (no engine) | ba_crash (fails on the second generation job) | j1_hang (J1 never answers)."""
import hashlib, json, os, time
from types import SimpleNamespace as N

__version__ = "fake"
MODE, LOG = os.environ.get("FAKE_MODE", "ok"), os.environ["FAKE_LOG"]


def log(**x):
    with open(LOG, "a") as f:
        f.write(json.dumps(x) + "\n")


class SamplingParams:
    def __init__(self, **k): self.k = k


class LLM:
    def __init__(self, **k):
        log(engine=k); self.k, self.calls = k, 0
        if MODE == "gen_crash" and "granite" in k["model"]: raise RuntimeError("fake engine failure")

    def get_tokenizer(self): return object()  # reteco.llm falls back to its own token estimate

    def chat(self, msgs, sp, **kw):
        self.calls += 1; judge = sp.k["max_tokens"] == 3; out = []
        if MODE == "ba_crash" and not judge and self.calls == 2: raise RuntimeError("fake crash during BA")
        if MODE == "j1_hang" and "35B" in self.k["model"]: log(hang=os.getpid()); time.sleep(3600)
        for m in msgs:
            u = m[-1]["content"]; h = int(hashlib.md5(u.encode()).hexdigest(), 16)
            log(model=self.k["model"], sampling=sp.k, call=self.calls, chat_kwargs=kw, msgs=m)
            t = str(3 + h % 3) if judge else ("I do not have enough information in the passages to answer this." if h % 5 == 0 else "The passages describe the main effect in some detail. They also mention a second cause that matters here.")
            out.append(N(prompt_token_ids=[0] * (len(u) // 4), outputs=[N(text=t, token_ids=[0] * len(t.split()), finish_reason="stop",
                         logprobs=[{i: N(decoded_token=str(i), logprob=-0.1 if str(i) == t else -4.0) for i in range(1, 6)}] if judge else None)]))
        return out
