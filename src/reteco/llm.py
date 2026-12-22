"""One place that builds vLLM engines for Phase 2B/2C (generation, judging, probing) on Kaggle T4s.
T4 (compute capability 7.5) has no bfloat16 in vLLM, so weights run in float16 (or 4-bit kernels for quantized
checkpoints). Multimodal checkpoints are loaded text-only. Mistral checkpoints use their native tokenizer."""
from __future__ import annotations

import os

HF_HOME = os.environ.setdefault("HF_HOME", "/tmp/hf")  # wiped between models by wipe_cache(); includes the Xet chunk cache


def make_llm(model: str, revision: str | None, tp: int, max_model_len: int, gpu_mem: float = 0.92, max_num_seqs: int = 128, **extra):
    gpu_mem = extra.pop("gpu_memory_utilization", gpu_mem); max_num_seqs = extra.pop("max_num_seqs", max_num_seqs)
    """max_num_seqs=128: hybrid (Mamba-style) models need it below their cache-block count (158-176 on a T4 pair), and
    it bounds activation memory for the others. The probe (results/phase2b/probe_v2) set these limits."""
    from vllm import LLM
    kw = dict(model=model, revision=revision, dtype="float16", tensor_parallel_size=tp, max_model_len=max_model_len,
              gpu_memory_utilization=gpu_mem, max_num_seqs=max_num_seqs, seed=0, enable_prefix_caching=True, **extra)
    if model.startswith("mistralai/"):
        kw.update(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
    try:  # text-only: no image/video encoder profiling
        return LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0})
    except Exception as e:
        if "modalit" not in str(e).lower() and "limit_mm" not in str(e).lower():
            raise
        return LLM(**kw)  # model has no multimodal inputs


def chat_kwargs(model: str) -> dict:
    """Thinking off for hybrid-reasoning chat templates (Qwen3.x and others ignore unknown keys); Mistral's native
    tokenizer takes no template arguments."""
    return {} if model.startswith("mistralai/") else {"chat_template_kwargs": {"enable_thinking": False}}


def wipe_cache() -> None:
    import shutil
    shutil.rmtree(HF_HOME, ignore_errors=True)


def prompt_len(tokenizer, msgs: list[dict]) -> int:
    """Token count of a chat prompt under the serving model's own template (Mistral tokenizers lack HF templates:
    fall back to a conservative estimate from the budget tokenizer)."""
    try:
        ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if hasattr(ids, "keys"):  # BatchEncoding (transformers >= 5) or dict
            ids = ids["input_ids"]
        return len(ids[0]) if ids and isinstance(ids[0], list) else len(ids)
    except Exception:
        from .gen import ntokens
        return int(1.3 * sum(ntokens(m["content"]) for m in msgs)) + 64


def fit(build, budget: int, tokenizer, limit: int) -> tuple[list[dict], int]:
    """build(budget) -> messages. Shrinks the evidence budget by 20% until the prompt fits in `limit` tokens."""
    msgs = build(budget)
    while prompt_len(tokenizer, msgs) > limit and budget > 500:
        budget = int(budget * 0.8); msgs = build(budget)
    return msgs, budget
