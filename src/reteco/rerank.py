"""Cross-encoder reranking of candidate pools (zero-shot or fine-tuned). Document ids never reach the model."""
from __future__ import annotations

import numpy as np


def load(name: str, device: str, max_len: int = 512):
    from sentence_transformers import CrossEncoder
    import torch
    kw = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    return CrossEncoder(name, device=device, max_length=max_len, **kw)


def rerank(model, query: str, docs: list[str], bs: int = 32) -> np.ndarray:
    return np.asarray(model.predict([(query, d) for d in docs], batch_size=bs, show_progress_bar=False), dtype=np.float32)
