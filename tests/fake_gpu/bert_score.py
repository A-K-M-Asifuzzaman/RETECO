"""Stand-in for bert_score in tests/pilot_smoke.py (constant scores)."""
import torch


def score(hyps, refs, **k):
    x = torch.full((len(hyps),), 0.5); return x, x, x
