"""Label-free inference checks for Phase 2C (synthetic data + all train turns; dev and test are never read).

1. A synthetic split with no labels at all (no answer, no gold ids, no subquestion_reasoning) runs through the 2c
   inference path (load_turns(gold_only=False) -> with_evidence -> prompt) for P1, P2 and PC.
2. Label invariance: the same conversations with canary labels give byte-identical prompts, and no canary appears.
3. The own-id check raises when a passage contains its own document id.
4. On all 2,113 train turns: replacing the reference answer and the gold ids by canaries changes no 2c prompt."""
import json, os, sys, tempfile
from copy import copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.gen import load_turns, prompt, with_evidence

CANARY = ("CANARY_REFERENCE_ANSWER", "CANARY_REASONING", "synth/gold_canary.txt", "CANARY_GOLD_TEXT")
docs = {"synth/a.txt": "Honeybees see ultraviolet light, which reveals nectar guides on flowers.",
        "synth/b.txt": "Bumblebees also detect polarised light and use it to navigate.",
        "synth/c.txt": "Flower colour perceived by insects differs from colour perceived by humans.",
        "synth/gold_canary.txt": "CANARY_GOLD_TEXT"}
turns = [{"turn_id": 1, "query": "Can bees see colours we cannot?", "conversation_history": "No previous conversation."},
         {"turn_id": 2, "query": "How does that help them?", "conversation_history": "User: Can bees see colours we cannot?\nAssistant: Yes, ultraviolet."}]
labels = {"answer": CANARY[0], "subquestion_reasoning": CANARY[1], "gold_doc_ids": [CANARY[2]]}
ev = {"synth/c1_turn_1": ["synth/a.txt", "synth/c.txt"], "synth/c1_turn_2": ["synth/b.txt", "synth/a.txt"]}

root = tempfile.mkdtemp()
os.makedirs(f"{root}/track2_recor/synth")
with open(f"{root}/track2_recor/synth/documents.jsonl", "w") as f:
    for k, v in docs.items():
        f.write(json.dumps({"doc_id": k, "content": v}) + "\n")
json.dump([{"id": "c1", "turns": turns}], open(f"{root}/track2_recor/synth/benchmark_free.json", "w"))
json.dump([{"id": "c1", "turns": [{**t, **labels} for t in turns]}], open(f"{root}/track2_recor/synth/benchmark_labelled.json", "w"))

assert load_turns(root, "synth", "free") == []  # the default keeps only turns with gold ids (the qrels universe)
free = with_evidence(root, load_turns(root, "synth", "free", gold_only=False), ev)
lab = with_evidence(root, load_turns(root, "synth", "labelled"), ev)
assert [t.reference for t in free] == ["", ""] and [t.reference for t in lab] == [CANARY[0]] * 2
for f_, l_ in zip(free, lab):
    for v in ("P1", "P2", "PC"):
        tf, tl = (f_, l_) if v != "PC" else (with_evidence(root, [f_], {k: [] for k in ev})[0], with_evidence(root, [l_], {k: [] for k in ev})[0])
        pf, pl = prompt(tf, v), prompt(tl, v)
        assert pf == pl, ("prompt depends on labels", v)
        text = json.dumps(pf)
        assert not any(c in text for c in CANARY) and not any(d in text for d in docs), v
assert "Passages:" in prompt(free[0], "P1")[1]["content"] and "ultraviolet" in prompt(free[0], "P1")[1]["content"]

leak = with_evidence(root, load_turns(root, "synth", "free", gold_only=False), ev)[0]
leak.passages = [leak.passages[0] + " (source: synth/a.txt)"]
try:
    prompt(leak, "P1")
    raise SystemExit("own-id check did not fire")
except ValueError:
    pass

# all train turns: canary reference and canary gold ids change no 2c prompt
R = "data/reteco_v1.1"
top5 = json.load(open("results/phase2c/evidence/train_oof_top5.json"))
real = [t for d in sorted(os.listdir(f"{R}/track2_recor")) for t in load_turns(R, d, "train")]
none = {k: [] for k in top5}
canary = []
for t in real:  # reference and gold ids replaced by canaries; nothing else changes
    c = copy(t); c.reference = CANARY[0]; c.doc_ids = [CANARY[2]]; c.passages = [CANARY[3]]; canary.append(c)
n = 0
for v, e in (("P1", top5), ("P2", top5), ("PC", none)):
    for a_, b_ in zip(with_evidence(R, real, e), with_evidence(R, canary, e)):
        p = prompt(a_, v)
        assert p == prompt(b_, v) and not any(x in json.dumps(p) for x in CANARY), (a_.domain, a_.tid, v)
        n += 1
print("test_p2c_labelfree: ok; synthetic label-free split, own-id check, label invariance on", n, "train prompts")
