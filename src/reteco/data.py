"""RETECO loaders. Topics are keyed by (domain, topic_id) because Track 2 ids collide across domains.

Doc-ID firewall: document ids are opaque keys. Model inputs are built only from text fields, and
`assert_no_doc_ids` guards every constructed input (Track 2 ids encode conversation + positive/negative).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from .text import clean

# patterns of RETECO document ids (Track 1: "<dom>/<8hex>_<4d>.txt"; Track 2: "<dom>_ex_<n>_(doc|neg|google_neg)_<n>")
_DOCID = re.compile(r"\b\w+/[0-9a-f]{8}_\d{4}\.txt\b|_ex_\d+_(?:doc|neg|google_neg)_\d+\b")


def assert_no_doc_ids(text: str) -> str:
    if _DOCID.search(text):
        raise ValueError(f"document id leaked into model input: {_DOCID.search(text).group(0)!r}")
    return text


@dataclass
class Topic:
    domain: str
    tid: str                      # official topic id (1a id, 1b step_id, Track 2 <conv>_turn_<n>)
    group: str                    # CV/bootstrap cluster: query id (Track 1) or conversation id (Track 2)
    query: str                    # cleaned query / current turn
    gold: set[str] = field(default_factory=set)
    step: str | None = None       # 1b step instruction
    history: list[tuple[str, str]] = field(default_factory=list)   # Track 2: previous (question, answer)


def corpus(root: str, track: str, domain: str) -> tuple[list[str], list[str]]:
    key = "id" if track == "track1_tempo" else "doc_id"
    ids, texts = [], []
    for ln in open(os.path.join(root, track, domain, "documents.jsonl"), encoding="utf-8"):
        r = json.loads(ln)
        ids.append(r[key]); texts.append(r["content"])
    return ids, texts


def track1(root: str, domain: str, split: str, steps: bool = False) -> list[Topic]:
    d = os.path.join(root, "track1_tempo", domain)
    if not steps:
        return [Topic(domain, r["id"], r["id"], clean(r["query"]), set(r["gold_ids"]))
                for r in map(json.loads, open(f"{d}/examples_{split}.jsonl"))]
    return [Topic(domain, s["step_id"], r["id"], clean(r["query"]), set(s["gold_ids"]), step=s["step_instruction"])
            for r in map(json.loads, open(f"{d}/steps_{split}.jsonl")) for s in r["steps"]]


def track2(root: str, domain: str, split: str) -> list[Topic]:
    out = []
    for c in json.load(open(os.path.join(root, "track2_recor", domain, f"benchmark_{split}.json"))):
        for i, t in enumerate(c["turns"]):
            if t["gold_doc_ids"]:
                out.append(Topic(domain, f"{c['id']}_turn_{t['turn_id']}", c["id"], t["query"], set(t["gold_doc_ids"]),
                                 history=[(p["query"], p["answer"]) for p in c["turns"][:i]]))
    return out


def render(t: Topic, mode: str = "query") -> str:
    """Model-facing text for a topic. Modes: query | query_step | step | history | history_questions."""
    if mode == "query":
        s = t.query
    elif mode == "query_step":
        s = f"{t.query}\n\nStep: {t.step}"
    elif mode == "step":
        s = t.step or ""
    elif mode == "history":
        h = "\n".join(f"Q: {q}\nA: {a}" for q, a in t.history)
        s = t.query + (f"\n\nConversation History:\n{h}" if h else "")
    elif mode == "history_questions":
        s = t.query + ("\n\nPrevious questions:\n" + "\n".join(q for q, _ in t.history) if t.history else "")
    else:
        raise ValueError(mode)
    return assert_no_doc_ids(s)
