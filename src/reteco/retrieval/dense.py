"""Dense retrieval: resumable sharded corpus encoding + exact inner-product search (GPU matmul).

ponytail: exact search, no ANN index -- per-domain corpora are <= 200k docs, so a (Q x D) matmul in chunks is
seconds on a T4. Add FAISS only if a corpus outgrows GPU memory.
"""
from __future__ import annotations

import os

import numpy as np
import torch

# query/document prompt conventions of each model family (from their model cards)
PROMPTS = {
    "BAAI/bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "BAAI/bge-large-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/e5-large-v2": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
    "Qwen/Qwen3-Embedding-0.6B": ("Instruct: Given a question, retrieve passages that help answer it\nQuery:", ""),
    "Qwen/Qwen3-Embedding-4B": ("Instruct: Given a question, retrieve passages that help answer it\nQuery:", ""),
}


def load(name: str, device: str, max_len: int = 512):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name, device=device)
    if device == "cuda":
        m.half()  # version-independent fp16 (the torch_dtype/dtype kwarg name changed across transformers releases)
    m.max_seq_length = max_len
    print(f"[dense] {name} dtype={next(m.parameters()).dtype} device={next(m.parameters()).device}", flush=True)
    return m


def encode_corpus(model, name: str, texts: list[str], out_dir: str, shard: int = 20000, bs: int = 128) -> np.ndarray:
    """Encode in shards saved as float16 .npy; finished shards are skipped on restart (Kaggle 12h limit)."""
    os.makedirs(out_dir, exist_ok=True)
    prefix = PROMPTS.get(name, ("", ""))[1]
    parts = []
    for i in range(0, len(texts), shard):
        p = f"{out_dir}/shard_{i // shard:04d}.npy"
        if not os.path.exists(p):
            import time
            t0 = time.time()
            e = model.encode([prefix + t for t in texts[i:i + shard]], batch_size=bs, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
            print(f"[dense] shard {i // shard} {len(e)} docs {len(e) / (time.time() - t0):.0f} docs/s", flush=True)
            np.save(p + ".tmp.npy", e.astype(np.float16)); os.replace(p + ".tmp.npy", p)
        parts.append(np.load(p))
    return np.concatenate(parts)


def encode_queries(model, name: str, queries: list[str], bs: int = 32) -> np.ndarray:
    return model.encode([PROMPTS.get(name, ("", ""))[0] + q for q in queries], batch_size=bs,
                        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)


def search(q: np.ndarray, d: np.ndarray, k: int = 1000, device: str = "cuda", chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    D = torch.from_numpy(d).to(dev, dt)
    k = min(k, D.shape[0])
    idx, sc = [], []
    for i in range(0, len(q), chunk):
        s = torch.from_numpy(q[i:i + chunk]).to(dev, dt) @ D.T
        v, j = s.float().topk(k, dim=1)
        idx.append(j.cpu().numpy()); sc.append(v.cpu().numpy())
    return np.concatenate(idx), np.concatenate(sc)
