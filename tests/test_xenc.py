"""Phase 1B input representation: question and most recent turn survive long histories; passage keeps its floor.
Uses cached tokenizers only (no model weights). Run: python tests/test_xenc.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from transformers import AutoTokenizer
from reteco.xenc import Encoder, legacy_pair, units

Q = "Is it your nervous system that tells your nose when to switch sides?"
LAST = "Q: Any idea how often the nasal cycle switches?\nA: About every two and a half hours on average."
OLD = "Q: How does the tissue in the nose switch nostrils?\nA: " + "The turbinates swell with blood and shrink again. " * 60
SUMMARY = "Earlier discussion covered: Turn 1: what are turbinates; Turn 2: why the side never blocks fully"
PASSAGE = "The nasal cycle is regulated by the hypothalamus through the autonomic nervous system. " * 80


def check(name, max_len=512, p_min=256):
    tok = AutoTokenizer.from_pretrained(name)
    E = Encoder(tok, max_len=max_len, p_min=p_min)
    n = lambda s: "".join(s.lower().split())
    dec = lambda ids: n(tok.decode(ids, skip_special_tokens=True))
    tt = lambda x: x["token_type_ids"] if "token_type_ids" in x else None
    p_full = E.passage(PASSAGE)

    # long history: question intact, most recent turn kept, oldest unit dropped, passage at its floor, total within budget
    hist = "\n".join([SUMMARY, OLD, OLD, LAST])
    assert len(units(hist)) == 4 and units(hist)[0].startswith("Earlier discussion")
    x = E.pair(E.query_side(Q, hist), p_full)
    assert len(x["input_ids"]) <= max_len
    text = dec(x["input_ids"])
    assert n(Q)[:40] in text, "current question lost"
    assert n("about every two and a half hours") in text, "most recent turn lost"
    assert n("earlier discussion") not in text, "oldest unit should be dropped first"
    a, b = E.pair(E.query_side(Q, hist), p_full), None
    n_pass = sum(1 for t in (tt(a) or []) if t == 1) if tt(a) is not None else None
    if n_pass is not None:
        assert n_pass - 1 >= p_min, ("passage below floor", n_pass)   # minus the trailing [SEP]

    # the legacy pair cuts the most recent turn: the bug this fixes
    old = dec(legacy_pair(tok, Q, hist, PASSAGE, max_len)["input_ids"])
    assert n("about every two and a half hours") not in old

    # most recent turn alone longer than the room: kept, cut at its end, question still first
    x = E.pair(E.query_side(Q, OLD), p_full)
    text = dec(x["input_ids"])
    assert len(x["input_ids"]) <= max_len and text.startswith(n("question: " + Q)[:20]) and n("turbinates swell") in text

    # empty history: no header, passage gets all the room
    x = E.pair(E.query_side(Q, ""), p_full)
    assert "history:" not in dec(x["input_ids"]) and len(x["input_ids"]) == max_len

    # follow-up reference: the referent of "it" lives in the last turn and must be in the input
    x = E.pair(E.query_side("How big does it get?", "Q: What is a flying lemur?\nA: The colugo is a gliding mammal."), p_full)
    assert "colugo" in dec(x["input_ids"])

    # passage truncation keeps the passage's beginning, cut only at its end
    a_len = len(E.pair(E.query_side(Q, ""), [])["input_ids"])
    x = E.pair(E.query_side(Q, ""), p_full)
    assert x["input_ids"][a_len - 1: a_len - 1 + 50] == p_full[:50]

    # short passage: history may use the unused passage budget
    short = E.passage("Short passage.")
    x = E.pair(E.query_side(Q, hist), short)
    assert n("short passage") in dec(x["input_ids"]) and len(x["input_ids"]) <= max_len

    # document ids never reach the model
    for bad in ("see biology_ex_12_doc_3", "bitcoin/b84abb6a_0004.txt"):
        try:
            E.query_side(bad, ""); raise AssertionError("doc id accepted")
        except ValueError:
            pass
    print("ok", name)


if __name__ == "__main__":
    check("cross-encoder/ms-marco-MiniLM-L-6-v2")
    check("BAAI/bge-reranker-v2-m3")          # XLM-R tokenizer, shared with bge-reranker-base
    check("cross-encoder/ms-marco-MiniLM-L-6-v2", max_len=256, p_min=128)
