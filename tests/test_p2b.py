"""Phase 2B input firewall and helpers. Needs data/reteco_v1.1 (train only; dev is never read here)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from reteco.gen import fold_of, load_turns, prompt
from reteco.judge import DIMENSIONS, judge_messages, macro, normalize
from p2b_generate import strip_cites

R = "data/reteco_v1.1"
folds = json.load(open("configs/folds_train_v1.json"))
raw = {}
for d in sorted(os.listdir(f"{R}/track2_recor")):
    for c in json.load(open(f"{R}/track2_recor/{d}/benchmark_train.json")):
        for t in c["turns"]:
            raw[(d, f"{c['id']}_turn_{t['turn_id']}")] = t
turns = [t for d in sorted(os.listdir(f"{R}/track2_recor")) for t in load_turns(R, d, "train")]
assert len(turns) == 2113 and {fold_of(folds, t) for t in turns} == {0, 1, 2, 3, 4}
for t in turns:
    for v in ("P0", "P1"):
        p = prompt(t, v)[1]["content"]          # prompt() itself raises if a document id leaks in
        r = raw[(t.domain, t.tid)]
        assert r["answer"].strip() not in p, "reference answer of the current turn in a generation prompt"
        assert r["subquestion_reasoning"].strip() not in p, "privileged subquestion_reasoning in a generation prompt"
        assert t.query.strip() in p and all(x.split()[0] in p for x in t.passages if x.split())
# history is the official string, verbatim (it contains earlier turns' reference answers by design of the release)
assert all(t.history == "" or t.history == raw[(t.domain, t.tid)]["conversation_history"] for t in turns)
# the judge sees the reference (evaluation only) but never a document id
m = judge_messages(turns[0], turns[0].passages, "An answer.", "faithfulness")[1]["content"]
assert turns[0].reference.strip() in m and "Criterion: faithfulness" in m
assert strip_cites("Bees see UV [1]. They also see blue [2, 3]. Done [1-2].") == "Bees see UV. They also see blue. Done."
assert normalize(1) == 0.0 and normalize(5) == 1.0
assert macro({d: 5 for d in DIMENSIONS}) == 1.0 and macro({**{d: 5 for d in DIMENSIONS}, "faithfulness": None}) is None
print("test_p2b: ok,", len(turns), "train turns checked")
