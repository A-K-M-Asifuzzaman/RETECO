"""One place that builds vLLM engines for Phase 2B/2C (generation, judging, probing) on Kaggle T4s.
T4 (compute capability 7.5) has no bfloat16 in vLLM, so weights run in float16 (or 4-bit kernels for quantized
checkpoints). Multimodal checkpoints are loaded text-only. Mistral checkpoints use their native tokenizer."""
from __future__ import annotations

import os

HF_HOME = os.environ.setdefault("HF_HOME", "/tmp/hf")  # wiped between models by wipe_cache(); includes the Xet chunk cache


def make_llm(model: str, revision: str | None, tp: int, max_model_len: int, gpu_mem: float = 0.90, **extra):
    from vllm import LLM
    kw = dict(model=model, revision=revision, dtype="float16", tensor_parallel_size=tp, max_model_len=max_model_len,
              gpu_memory_utilization=gpu_mem, seed=0, enable_prefix_caching=True, **extra)
    if model.startswith("mistralai/"):
        kw.update(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
    try:  # text-only: no image/video encoder profiling
        return LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0})
    except Exception as e:
        if "modalit" not in str(e).lower() and "limit_mm" not in str(e).lower():
            raise
        return LLM(**kw)  # model has no multimodal inputs


def wipe_cache() -> None:
    import shutil
    shutil.rmtree(HF_HOME, ignore_errors=True)
