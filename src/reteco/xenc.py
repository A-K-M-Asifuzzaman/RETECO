"""Cross-encoder input for Track 2 with an explicit token budget (Phase 1B).

Segment A = "Question: <current turn>" + " History:" + the most recent history units that fit, oldest first.
Segment B = the passage, cut at its end only.
Budget, in the model's own tokens: the question keeps up to `q_max`, the passage keeps at least `p_min` (or all of
itself when shorter), and history gets the rest. History units are dropped oldest first. The most recent unit is
always kept, cut at its end if it alone overflows.
A unit is one official "Q: ..\\nA: .." pair, or the organizers' "Earlier discussion covered: .." summary line.
Phase 1A instead joined question+history into one string and cut the longer side from its END ("longest_first"),
which deletes the most recent turns first. That is `legacy_pair`, kept only for the diagnostic.
Only text reaches the model; `assert_no_doc_ids` guards the query side.
"""
from __future__ import annotations

import re

from .data import assert_no_doc_ids


def units(history_text: str) -> list[str]:
    """Official conversation_history -> units, oldest first."""
    return [u.strip() for u in re.split(r"\n(?=Q: )", history_text.strip()) if u.strip()] if history_text else []


def pack(q: list[int], hist: list[list[int]], hdr: list[int], p: list[int], room: int, q_max: int, p_min: int):
    """Token-id budgeting. room = max_len minus the model's special tokens. Returns (segment_a, segment_b)."""
    q = q[:q_max]
    h_room = room - len(q) - min(len(p), p_min) - len(hdr)
    h: list[int] = []
    for u in reversed(hist):
        if len(h) + len(u) <= h_room:
            h = u + h
        else:
            if not h and h_room > 0:
                h = u[:h_room]
            break
    a = q + (hdr + h if h else [])
    return a, p[: room - len(a)]


class Encoder:
    """Tokenize-once encoder: per-topic segment A and per-document passage ids are cached by the caller's keys."""

    def __init__(self, tok, max_len: int = 512, q_max: int = 64, p_min: int = 256):
        self.tok, self.max_len, self.q_max, self.p_min = tok, max_len, q_max, p_min
        self.room = max_len - tok.num_special_tokens_to_add(pair=True)
        self.hdr = self._ids(" History:")
        # special-token template learned from one sample pair: works on any tokenizer version (v5 dropped prepare_for_model)
        a, b = self._ids("a"), self._ids("b")
        x = tok("a", "b")
        ids, tt = x["input_ids"], x.get("token_type_ids")
        i = next(k for k in range(len(ids)) if ids[k:k + len(a)] == a)
        j = next(k for k in range(i + len(a), len(ids)) if ids[k:k + len(b)] == b)
        self.pre, self.mid, self.post = ids[:i], ids[i + len(a):j], ids[j + len(b):]
        self.tt = None if tt is None else (tt[i], tt[j])
        assert len(self.pre) + len(self.mid) + len(self.post) == tok.num_special_tokens_to_add(pair=True)

    def _ids(self, s: str, cap: int | None = None) -> list[int]:
        kw = {"truncation": True, "max_length": cap} if cap else {}
        return self.tok(s, add_special_tokens=False, **kw)["input_ids"]

    def query_side(self, query: str, history_text: str) -> tuple[list[int], list[list[int]]]:
        assert_no_doc_ids(query); assert_no_doc_ids(history_text)
        return self._ids("Question: " + query, self.q_max), [self._ids("\n" + u, self.room) for u in units(history_text)]

    def passage(self, text: str) -> list[int]:
        return self._ids(text, self.room)

    def pair(self, qside, p_ids: list[int]) -> dict:
        a, b = pack(qside[0], qside[1], self.hdr, p_ids, self.room, self.q_max, self.p_min)
        ids = self.pre + a + self.mid + b + self.post
        out = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if self.tt is not None:
            na = len(self.pre) + len(a) + len(self.mid)
            out["token_type_ids"] = [self.tt[0]] * na + [self.tt[1]] * (len(ids) - na)
        return out

    def batch(self, pairs: list[dict]):
        return self.tok.pad(pairs, return_tensors="pt")


def legacy_pair(tok, query: str, history_text: str, passage: str, max_len: int = 512) -> dict:
    """Phase 1A input (render mode 'history' + longest_first), for the truncation diagnostic only."""
    a = query + (f"\n\nConversation History:\n{history_text}" if history_text else "")
    return tok(assert_no_doc_ids(a), passage, truncation="longest_first", max_length=max_len)
