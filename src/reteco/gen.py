"""Track 2 generation inputs and prompts (Sub-tracks 2b and 2c).

Inference inputs are only: the current question, the official `conversation_history` string, and the passages
(2b: the organizer gold passages; 2c: our own top-5 retrieved passages). Reference answers, `subquestion_reasoning`,
its metadata and document ids never enter a prompt: references are used only for evaluation, and every prompt
passes the doc-id firewall in reteco.data.
"""
from __future__ import annotations

import html
import json
import os
import re
from copy import copy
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


def load_turns(root: str, domain: str, split: str, gold_only: bool = True) -> list[Turn]:
    """Every turn with gold evidence (as the official qrels), with gold passage text attached. Ids missing from the
    corpus are dropped (2 such train ids in v1.1). gold_only=False keeps label-free turns too (2c inference on a split
    without gold ids; their passages come from with_evidence)."""
    out = []
    for c in json.load(open(os.path.join(root, "track2_recor", domain, f"benchmark_{split}.json"))):
        for t in c["turns"]:
            if t.get("gold_doc_ids") or not gold_only:
                h = t.get("conversation_history") or ""
                out.append(Turn(domain, f"{c['id']}_turn_{t['turn_id']}", c["id"], int(t["turn_id"]), t["query"],
                                "" if h.strip() == "No previous conversation." else h, list(t.get("gold_doc_ids") or []),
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
        t.passages = [clean_passage(text[d]) for d in t.doc_ids]


def with_evidence(root: str, turns: list[Turn], ev: dict[str, list[str]]) -> list[Turn]:
    """2c: copies of `turns` carrying their own evidence. ev maps 'domain/turn_id' to doc ids in rank order (the
    retrieved top-5; [] for the closed-book baseline). A turn missing from ev is an error, never silently empty.
    Turn ids repeat across domains, so the key always includes the domain."""
    out = []
    for t in turns:
        c = copy(t); c.doc_ids = list(ev[f"{t.domain}/{t.tid}"]); out.append(c)
    for d in {t.domain for t in out}:
        attach(root, d, [t for t in out if t.domain == d])
    return out


_PAGE = re.compile(r"<(?:!doctype|html|body|head|div|script|meta|span|p|a)\b[^>]*>", re.I)
_BLOCK = re.compile(r"<(script|style|noscript|svg|iframe)\b.*?</\1\s*>", re.I | re.S)
_TAG, _LONG, _HWS = re.compile(r"<[^>]+>"), re.compile(r"\S{80,}"), re.compile(r"[ \t]+")


def clean_passage(p: str) -> str:
    """Raw web-page dumps (over 20,000 characters with page markup; 3 gold passages in train, all earth_science) are
    reduced to their visible text. Everything else, including short HTML/JS code examples whose markup is the
    evidence, is left untouched."""
    if len(p) < 20000 or len(_PAGE.findall(p)) < 5:
        return p
    x = html.unescape(_TAG.sub(" ", _BLOCK.sub(" ", p)))
    return re.sub(r"\n\s*\n+", "\n\n", _HWS.sub(" ", _LONG.sub(" ", x))).strip()


# Evidence budgets are counted with one fixed tokenizer for every model (the probe showed word counts are unreliable).
BUDGET_TOKENIZER = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
_tok = None


def ntokens(text: str) -> int:
    return len(_tokenizer()(text, add_special_tokens=False)["input_ids"])


def _tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(BUDGET_TOKENIZER[0], revision=BUDGET_TOKENIZER[1])
    return _tok


def clip_tokens(text: str, n: int) -> tuple[str, int]:
    """First n budget-tokens of text; returns (text, tokens used)."""
    ids = _tokenizer()(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= n:
        return text, len(ids)
    return _tokenizer().decode(ids[:n]) + " ...", n


def evidence_blocks(passages: list[str], budget: int) -> list[str]:
    """Numbered passages in order until the token budget is spent; the last kept passage is clipped."""
    left, blocks = budget, []
    for i, p in enumerate(passages, 1):
        if left <= 0:
            break
        q, used = clip_tokens(p.strip(), left)
        left -= used
        blocks.append(f"[{i}] {q}")
    return blocks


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
    # Phase 2C (docs/phase2c/EXECUTION_PLAN.md). P2 = P1 + calibrated abstention; its wording may be revised once,
    # on the fold-0 pilot only, before folds 1-4 are generated. PC = P1 without evidence (closed-book baseline).
    "P2": ("Answer the user's current question using only the information in the passages. Interpret the question in "
           "the context of the conversation: resolve references such as 'it' or 'that' to what was discussed. Reply "
           "directly and conversationally in about 3 to 5 sentences. Do not refer to the passages by number, and do not "
           "add facts that the passages do not support. If the passages do not contain the information needed to answer, "
           "do not guess: say plainly that you do not have enough information to answer. If they cover only part of the "
           "question, answer that part and say what is missing."),
    "PC": ("Answer the user's current question. Interpret the question in the context of the conversation: resolve "
           "references such as 'it' or 'that' to what was discussed. Reply directly and conversationally in about 3 to 5 "
           "sentences."),
}


def clip_words(text: str, n: int) -> str:
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


def prompt(t: Turn, variant: str = "P0", passage_tokens: int = 24000) -> list[dict]:
    """Chat messages for one turn. passage_tokens caps the total evidence (budget tokenizer; kept in order, the last
    kept passage clipped); how often the cap binds is reported with every run."""
    blocks = evidence_blocks(t.passages, passage_tokens)
    hist = t.history.strip() or "(This is the first question of the conversation.)"
    ev = "Passages:\n\n" + "\n\n".join(blocks) + "\n\n" if blocks else ""  # closed book: no passage section
    user = f"Conversation so far:\n{hist}\n\n{ev}Current question: {t.query.strip()}\n\n{VARIANTS[variant]}"
    if any(d in user for d in t.doc_ids):  # Track 2 ids do not match the generic pattern: check this turn's own ids
        raise ValueError(f"document id leaked into model input: {t.tid}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": assert_no_doc_ids(user)}]


def evidence_words(t: Turn) -> int:
    return sum(len(p.split()) for p in t.passages)


def evidence_tokens(t: Turn) -> int:
    return sum(ntokens(p) for p in t.passages)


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
