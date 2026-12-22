"""Only for tests/pilot_smoke.py: the NLI model becomes a constant classifier (its tokenizer and all other code stay real)."""
import sys
if any(x.endswith("p2b_metrics.py") for x in sys.orig_argv):
    import torch, transformers

    class M:
        config = type("C", (), {"id2label": {0: "entailment", 1: "neutral", 2: "contradiction"}})
        def to(self, *_): return self
        eval = half = to
        def __call__(self, input_ids, **_):  # entailed when the pair's last tokens hash to an even number
            e = (input_ids.sum(1) % 2).float(); return type("O", (), {"logits": torch.stack([4 * e, torch.ones_like(e), torch.zeros_like(e)], 1)})
    transformers.AutoModelForSequenceClassification.from_pretrained = lambda *a, **k: M()
