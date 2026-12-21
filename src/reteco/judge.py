"""Local PROXY for the official RETECO generation judge (Sub-tracks 2b/2c).

What follows the official plan (docs/evaluation.html): five independent dimensions, a separate focused prompt for
each, a 1-5 integer Likert score, normalization (s - 1) / 4 and a macro-average over dimensions. The dimension
questions are quoted from the official table.
What is ours: the rubric anchors, the prompt wording, the materials shown (the official ones are unreleased), and the
open-weight judge model (the official judge is GPT-4o). Scores from this module are never official scores.
"""
from __future__ import annotations

from .data import assert_no_doc_ids
from .gen import Turn, clip_words

DIMENSIONS = {
    "correctness": ("Are the response's factual claims accurate?",
                    "Treat the passages and the reference answer as ground truth.",
                    {5: "every factual claim is accurate", 4: "accurate apart from a minor imprecision",
                     3: "a mix of accurate and inaccurate claims, or one significant error", 2: "mostly inaccurate",
                     1: "wrong throughout, or no factual content that addresses the question"}),
    "completeness": ("Does it cover the information needed by the turn?",
                     "Compare with the key points of the reference answer that the current question needs.",
                     {5: "covers all the needed key points", 4: "covers most of them", 3: "covers about half of them",
                      2: "covers only a small part of them", 1: "covers none of them"}),
    "relevance": ("Does it directly address the user's current need?",
                  "Focus on the current question, read in the context of the conversation.",
                  {5: "directly and fully addresses the current question", 4: "addresses it with minor digressions",
                   3: "partly addresses it or is substantially padded", 2: "mostly about something else",
                   1: "does not address the current question"}),
    "coherence": ("Does it fit the preceding dialogue?",
                  "Consider whether it continues the conversation naturally: references to earlier turns are resolved "
                  "correctly, it does not needlessly repeat earlier answers, and it does not contradict them.",
                  {5: "a natural, consistent continuation of the dialogue", 4: "fits well with a small awkwardness",
                   3: "noticeable mismatch with the dialogue", 2: "largely ignores or misreads the dialogue",
                   1: "contradicts or is unrelated to the dialogue"}),
    "faithfulness": ("Is it supported by supplied or retrieved passages?",
                     "Judge only against the passages; ignore the reference answer and your own knowledge.",
                     {5: "every claim is supported by the passages", 4: "nearly every claim is supported",
                      3: "some claims are unsupported", 2: "most claims are unsupported",
                      1: "contradicts the passages or is unrelated to them"}),
}

JUDGE_SYSTEM = "You are a careful, impartial evaluator of answers in information-seeking conversations."


def judge_messages(t: Turn, passages: list[str], response: str, dim: str, passage_words: int = 12000) -> list[dict]:
    """Shared prefix (everything up to the response) followed by the dimension block, so prefix caching serves all five."""
    left, blocks = passage_words, []
    for i, p in enumerate(passages, 1):
        if left <= 0:
            break
        q = clip_words(p.strip(), left); left -= len(q.split()); blocks.append(f"[{i}] {q}")
    q, how, anchors = DIMENSIONS[dim]
    body = (f"You will rate one assistant response in a conversation.\n\nConversation so far:\n"
            f"{t.history.strip() or '(This is the first question of the conversation.)'}\n\nPassages:\n\n" + "\n\n".join(blocks) +
            f"\n\nCurrent question: {t.query.strip()}\n\nReference answer:\n{t.reference.strip()}\n\n"
            f"Response to rate:\n<<<\n{response.strip()}\n>>>\n\n"
            f"Criterion: {dim}. {q} {how}\nScale:\n" + "\n".join(f"{k}: {v}" for k, v in sorted(anchors.items(), reverse=True)) +
            "\n\nReply with a single integer from 1 to 5 and nothing else.")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": assert_no_doc_ids(body)}]


def normalize(score: float) -> float:
    return (score - 1.0) / 4.0


def macro(scores: dict[str, float | None]) -> float | None:
    v = [normalize(s) for s in scores.values() if s is not None]
    return sum(v) / len(v) if len(v) == len(DIMENSIONS) else None
