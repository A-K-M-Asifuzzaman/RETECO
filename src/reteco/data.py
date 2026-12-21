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
    history_text: str = ""        # Track 2: official conversation_history verbatim (abbreviates old turns in long dialogues)
    time: list[str] = field(default_factory=list)                  # Track 1 query_guidance: anchors + temporal signals
    plan: list[str] = field(default_factory=list)                  # Track 1 query_guidance: retrieval-plan actions


def corpus(root: str, track: str, domain: str) -> tuple[list[str], list[str]]:
    key = "id" if track == "track1_tempo" else "doc_id"
    ids, texts = [], []
    for ln in open(os.path.join(root, track, domain, "documents.jsonl"), encoding="utf-8"):
        r = json.loads(ln)
        ids.append(r[key]); texts.append(r["content"])
    return ids, texts


def guidance(root: str, domain: str, split: str) -> dict[str, dict[str, list[str]]]:
    """Only the query_guidance fields the organizers release IN FULL with the Track 1 test questions (data page, Dec 2026).
    The plan's gold_ids, gold_passage_annotations and the fields redacted at test time are never read into a Topic."""
    out = {}
    for r in map(json.loads, open(os.path.join(root, "track1_tempo", domain, f"guidance_{split}.jsonl"))):
        g = r["query_guidance"]
        out[r["id"]] = {"time": list(dict.fromkeys((g.get("key_time_anchors") or []) + (g.get("query_temporal_signals") or []))),
                        "plan": [p["action"] for p in g.get("retrieval_plan") or []]}
    return out


def track1(root: str, domain: str, split: str, steps: bool = False) -> list[Topic]:
    d = os.path.join(root, "track1_tempo", domain)
    g = guidance(root, domain, split)
    if not steps:
        return [Topic(domain, r["id"], r["id"], clean(r["query"]), set(r["gold_ids"]), **g.get(r["id"], {}))
                for r in map(json.loads, open(f"{d}/examples_{split}.jsonl"))]
    return [Topic(domain, s["step_id"], r["id"], clean(r["query"]), set(s["gold_ids"]), step=s["step_instruction"],
                  **g.get(r["id"], {}))
            for r in map(json.loads, open(f"{d}/steps_{split}.jsonl")) for s in r["steps"]]


def track2(root: str, domain: str, split: str, labeled: bool | None = None) -> list[Topic]:
    """labeled (default: split != "test"): keep only turns with gold, as the official qrels do. Unseen questions
    (labeled=False) keep every turn and never need gold_doc_ids."""
    labeled = split != "test" if labeled is None else labeled
    out = []
    for c in json.load(open(os.path.join(root, "track2_recor", domain, f"benchmark_{split}.json"))):
        for i, t in enumerate(c["turns"]):
            if t.get("gold_doc_ids") or not labeled:
                h = t.get("conversation_history") or ""
                out.append(Topic(domain, f"{c['id']}_turn_{t['turn_id']}", c["id"], t["query"], set(t.get("gold_doc_ids") or []),
                                 history=[(p["query"], p["answer"]) for p in c["turns"][:i]],
                                 history_text="" if h == "No previous conversation." else h))
    return out


def render(t: Topic, mode: str = "query") -> str:
    """Model-facing text for a topic. Modes: query | query_time | query_plan | query_step | step | step_first |
    history | history_questions. step_first puts the decisive text before encoder truncation."""
    if mode == "query":
        s = t.query
    elif mode == "query_step":
        s = f"{t.query}\n\nStep: {t.step}"
    elif mode == "query_time":
        s = t.query + (f"\n\nTime: {'; '.join(t.time)}" if t.time else "")
    elif mode == "query_plan":
        s = t.query + (f"\n\nPlan: {' '.join(t.plan)}" if t.plan else "")
    elif mode == "step":
        s = t.step or ""
    elif mode == "step_first":
        s = f"{t.step}\n\nQuestion: {t.query}"
    elif mode == "history":   # never rebuild from t.history: that restores answers the official input field leaves out
        s = t.query + (f"\n\nConversation History:\n{t.history_text}" if t.history_text else "")
    elif mode == "history_questions":
        s = t.query + ("\n\nPrevious questions:\n" + "\n".join(q for q, _ in t.history) if t.history else "")
    else:
        raise ValueError(mode)
    return assert_no_doc_ids(s)
