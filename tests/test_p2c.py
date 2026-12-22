"""Phase 2C checks. Needs data/reteco_v1.1 (train only; dev and test are never read here).
- 2B prompts are byte-identical to the Phase 2B construction (the 2C changes must not move any 2B result);
- the evidence file covers every train turn with 5 corpus ids, keyed by domain (turn ids repeat across domains);
- 2C prompts (P1/P2 on retrieved top-5, PC closed book) pass the doc-id firewall and carry no reference answer or
  subquestion_reasoning of the current turn; the closed-book prompt has no passage section;
- strata agree with the gold ids."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.gen import SYSTEM, VARIANTS, evidence_blocks, load_turns, prompt, with_evidence

R = "data/reteco_v1.1"
raw, corpus, turns = {}, {}, []
for d in sorted(os.listdir(f"{R}/track2_recor")):
    for c in json.load(open(f"{R}/track2_recor/{d}/benchmark_train.json")):
        for t in c["turns"]:
            raw[(d, f"{c['id']}_turn_{t['turn_id']}")] = t
    corpus[d] = {json.loads(l)["doc_id"] for l in open(f"{R}/track2_recor/{d}/documents.jsonl")}
    turns += load_turns(R, d, "train")


def phase2b_prompt(t, variant, passage_tokens=24000):  # the Phase 2B construction, verbatim
    blocks = evidence_blocks(t.passages, passage_tokens)
    hist = t.history.strip() or "(This is the first question of the conversation.)"
    user = (f"Conversation so far:\n{hist}\n\nPassages:\n\n" + "\n\n".join(blocks) +
            f"\n\nCurrent question: {t.query.strip()}\n\n{VARIANTS[variant]}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


for t in turns:
    for v in ("P0", "P1"):
        assert prompt(t, v) == phase2b_prompt(t, v), (t.domain, t.tid, v)

ev = json.load(open("results/phase2c/evidence/train_oof_top5.json"))
strata = json.load(open("results/phase2c/evidence/train_oof_strata.json"))
assert len(ev) == len(turns) == 2113 and set(ev) == {f"{t.domain}/{t.tid}" for t in turns} == set(strata)
assert all(len(v) == 5 == len(set(v)) and set(v) <= corpus[k.split("/")[0]] for k, v in ev.items())
for t in turns:
    s = strata[f"{t.domain}/{t.tid}"]; hit = len(set(ev[f"{t.domain}/{t.tid}"]) & set(t.doc_ids))
    assert s["gold_in_top5"] == hit and s["n_gold"] == len(t.doc_ids)

rag = with_evidence(R, turns, ev)
closed = with_evidence(R, turns, {k: [] for k in ev})
assert all(len(t.passages) == 5 for t in rag) and all(t.passages == [] for t in closed)
assert all(a.doc_ids != b.doc_ids or a.passages == b.passages for a, b in zip(turns, rag))  # originals untouched
assert turns[0].passages and turns[0].doc_ids != [] and closed[0].reference == turns[0].reference
for t, c in zip(rag, closed):
    r = raw[(t.domain, t.tid)]
    for msgs in (prompt(t, "P1"), prompt(t, "P2"), prompt(c, "PC")):  # prompt() raises if a document id leaks in
        p = msgs[1]["content"]
        assert r["answer"].strip() not in p and r["subquestion_reasoning"].strip() not in p and t.query.strip() in p
    assert "Passages:" not in prompt(c, "PC")[1]["content"] and "Passages:" in prompt(t, "P2")[1]["content"]
try:
    with_evidence(R, turns[:1], {})
    raise SystemExit("a turn missing from the evidence file must be an error")
except KeyError:
    pass
# registered pilot sample: fold 0 only, every domain, judge subset inside the generation sample
folds = json.load(open("configs/folds_train_v1.json"))
from reteco.gen import fold_of
pg, pj = json.load(open("results/phase2c/pilot_generate.json")), json.load(open("results/phase2c/pilot_judge.json"))
f0 = {f"{t.domain}/{t.tid}" for t in turns if fold_of(folds, t) == 0}
assert len(pg) == 120 == len(set(pg)) and len(pj) == 40 and set(pj) <= set(pg) <= f0
assert {k.split("/")[0] for k in pg} == {k.split("/")[0] for k in pj} == set(corpus)
assert {strata[k]["stratum"] for k in pj} == {"none", "partial", "all"}
print("test_p2c: ok,", len(turns), "train turns;", {k: sum(s["stratum"] == k for s in strata.values()) for k in ("none", "partial", "all")})
