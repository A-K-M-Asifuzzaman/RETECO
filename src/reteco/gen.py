"""Track 2 generation inputs and prompts (Sub-tracks 2b and 2c).

Inference inputs are only: the current question, the official `conversation_history` string, and the passages
(2b: the organizer gold passages; 2c: our own top-5 retrieved passages). Reference answers, `subquestion_reasoning`,
its metadata and document ids never enter a prompt: references are used only for evaluation, and every prompt
passes the doc-id firewall in reteco.data.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .data import assert_no_doc_ids


@dataclass
class Turn:
    domain: str
    tid: str                  # official topic id <conversation_id>_turn_<turn_id>
    conv: str                 # bootstrap / CV cluster
    turn_id: int
    query: str
    history: str              # official conversation_history ("" for the first turn)
    doc_ids: list[str]        # 2b: gold ids in release order; 2c: retrieved top-5
    passages: list[str] = field(default_factory=list)
    reference: str = ""       # evaluation only, never a model input


def load_turns(root: str, domain: str, split: str) -> list[Turn]:
    """Every turn with gold evidence (as the official qrels), with gold passage text attached. Ids missing from the
    corpus are dropped (2 such train ids in v1.1)."""
    out = []
    for c in json.load(open(os.path.join(root, "track2_recor", domain, f"benchmark_{split}.json"))):
        for t in c["turns"]:
            if t.get("gold_doc_ids"):
                h = t.get("conversation_history") or ""
                out.append(Turn(domain, f"{c['id']}_turn_{t['turn_id']}", c["id"], int(t["turn_id"]), t["query"],
                                "" if h.strip() == "No previous conversation." else h, list(t["gold_doc_ids"]),
                                reference=t.get("answer") or ""))
    attach(root, domain, out)
    return out


def attach(root: str, domain: str, turns: list[Turn]) -> None:
    need = {d for t in turns for d in t.doc_ids}
    text = {}
    with open(os.path.join(root, "track2_recor", domain, "documents.jsonl")) as f:
        for line in f:
            j = json.loads(line)
            if j["doc_id"] in need:
                text[j["doc_id"]] = j["content"]
    for t in turns:
        t.doc_ids = [d for d in t.doc_ids if d in text]
        t.passages = [text[d] for d in t.doc_ids]


def fold_of(folds: dict, t: Turn) -> int:
    """configs/folds_train_v1.json maps each train conversation id to one of 5 folds (per domain)."""
    return folds["track2_recor"][t.domain][str(t.conv)]


SYSTEM = "You are a knowledgeable assistant in an ongoing conversation with a user."

# Prompt variants. P0 is the plain baseline; later variants are registered experiments (docs/phase2b/PREREGISTRATION.md).
VARIANTS = {
    "P0": "Answer the user's current question.",
    "P1": ("Answer the user's current question using only the information in the passages. Interpret the question in "
           "the context of the conversation: resolve references such as 'it' or 'that' to what was discussed. Reply "
           "directly and conversationally in about 3 to 5 sentences. Do not mention the passages or refer to them by number, "
           "and do not add facts that the passages do not support."),
}


def clip_words(text: str, n: int) -> str:
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


def prompt(t: Turn, variant: str = "P0", passage_words: int = 20000) -> list[dict]:
    """Chat messages for one turn. passage_words caps the total evidence (kept in order; the last kept passage is
    clipped); the cap and how often it binds are reported with every run."""
    left, blocks = passage_words, []
    for i, p in enumerate(t.passages, 1):
        if left <= 0:
            break
        q = clip_words(p.strip(), left)
        left -= len(q.split())
        blocks.append(f"[{i}] {q}")
    hist = t.history.strip() or "(This is the first question of the conversation.)"
    user = (f"Conversation so far:\n{hist}\n\nPassages:\n\n" + "\n\n".join(blocks) +
            f"\n\nCurrent question: {t.query.strip()}\n\n{VARIANTS[variant]}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": assert_no_doc_ids(user)}]


def evidence_words(t: Turn) -> int:
    return sum(len(p.split()) for p in t.passages)


def write_answers(path: str, rows: list[dict]) -> None:
    """Provisional output format: the evaluation page specifies UTF-8 JSONL with a target turn id and the answer; the
    platform schema is unreleased, so the id is the official topic id and the domain is kept for scoring."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"turn_id": r["tid"], "domain": r["domain"], "answer": r["answer"]}, ensure_ascii=False) + "\n")


def read_answers(path: str) -> dict[tuple[str, str], str]:
    out = {}
    for line in open(path, encoding="utf-8"):
        j = json.loads(line)
        out[(j["domain"], j["turn_id"])] = j["answer"]
    return out
