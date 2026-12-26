"""Abstention-aware claim classification (docs/phase2c/AMENDMENT_1_ABSTENTION.md). One rule for every system: nothing here
sees a system name, the question, the gold coverage or a judge score.

A sentence is an ABSTENTION only if all of it says that the supplied evidence lacks something, or that the assistant cannot
answer from it. Everything else is a factual claim, and doubt counts as a claim:
- a sentence that also states something ("..., but the dose is 5 mg") is MIXED and stays a claim;
- "the passages do not say THAT x", "no evidence that x" and "No, ..." deny something: claims;
- "scientists do not know why" and "we cannot determine both at once" are about the world: claims."""
import re

VERSION = 1
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")  # identical to scripts/p2b_metrics.py: its flags follow this order

_ADV = r"(?:(?:also|actually|explicitly|specifically|directly|clearly|currently|unfortunately|further|fully|themselves|itself) )*"
_GIVEN = r"(?:provided|available|given|supplied|retrieved)"
_EV = (rf"(?:(?:the|these|this|any|my) )?(?:(?:{_GIVEN} )?(?:passages?|texts?|documents?|contexts?|excerpts?)|{_GIVEN} (?:information|material|sources?|evidence|details)"
       rf"|(?:information|material|sources?|evidence|details|text|passages?) (?:{_GIVEN}|shared|i have|i was given|you provided|you shared))(?: (?:{_GIVEN}|here|above|alone))*")
_INFO = r"(?:information|details?|data|mention|indication|evidence|specifics|explanation|discussion|description|guidance|context)"
_NOT = r"(?:do(?:es)? not|don't|doesn't)"
_VERB = r"(?:contain|provide|give|include|offer|have|mention|state|specify|say|address|discuss|describe|cover|explain|detail|answer|clarify|list|identify|quantify|estimate|evaluate|define|break down|compare)"
_WH = r"(?:whether|if|what|when|where|which|who|why|how)"
_NEG = rf"(?:{_NOT} {_ADV}(?:{_VERB}\b(?! {_ADV}that\b)|(?:show|indicate|reveal|report|tell|suggest|confirm)\b(?: us| me)? {_WH}\b))"
_NO = r"(?:no|not enough|not any|insufficient|not sufficient)"
_LINK = r"(?:(?:however|therefore|thus|hence|so|consequently|unfortunately|additionally|also|and|but|still|as a result|in short|overall|since|because|as|although|though|while|i'm sorry|i am sorry|sorry),? )*"
_BASED = rf"(?:(?:(?:based|relying) (?:only |solely |strictly |just )?on|using (?:only |just )?|from|in|within|according to|given|going by) (?:{_EV}|what's {_GIVEN}|what is {_GIVEN})(?: alone)?,? )?"
_CANT = r"(?:cannot|can't|can not|am unable to|am not able to|are unable to|are not able to)"
_KNOW = r"(?:answer|determine|say|tell(?! apart)|confirm|infer|state|verify|judge|be sure|be certain|conclude|provide|give|offer)"
_EVIDENCE = rf"{_EV} {_ADV}(?:{_NEG}|(?:lacks?|(?:has|have|gives?|contains?|provides?|offers?|includes?|makes?) {_NO}) (?:\w+ ){{0,2}}{_INFO}\b)"
_SELF = rf"i {_ADV}(?:lack (?:\w+ ){{0,3}}{_INFO}\b|{_CANT} {_ADV}{_KNOW}\b(?! that\b)|(?:do not|don't) {_ADV}(?:have|see|find) (?:\w+ ){{0,3}}{_INFO}\b)"
# these name neither the assistant nor the evidence by themselves: the sentence must name the supplied evidence as well
_NEEDS = (rf"(?:we {_CANT} {_ADV}{_KNOW}\b(?! that\b)|(?:there is|there's|there are) {_NO} (?:\w+ ){{0,2}}{_INFO}\b"
          rf"|it (?:is not possible|is impossible|isn't possible) to {_KNOW}\b(?! that\b)|it (?:cannot|can't) be (?:determined|answered|confirmed|inferred)\b(?! that\b))")
_FOLLOW = rf"(?:(?:they|it) {_ADV}{_NEG}|nor (?:do|does) (?:they|it|{_EV}) {_ADV}{_VERB}\b(?! that\b))"  # only after a full abstention
_HEAD = rf"^{_LINK}{_BASED}{_LINK}"

_ALONE = re.compile(rf"{_HEAD}(?:{_EVIDENCE}|{_SELF})", re.I)
_IF_NAMED = re.compile(rf"{_HEAD}{_NEEDS}", re.I)
_AFTER = re.compile(rf"{_HEAD}{_FOLLOW}", re.I)
_ANY = re.compile(rf"\b(?:{_EVIDENCE}|{_SELF})", re.I)
_ANY_IF_NAMED = re.compile(rf"\b(?:{_NEEDS}|(?:they|it) {_ADV}{_NEG})", re.I)
_NAMED = re.compile(rf"\b{_EV}\b|\bwhat(?:'s| is| was) (?:{_GIVEN}|shared)\b", re.I)
_DENIES = re.compile(r"\b(?:evidence|indicat\w*|suggest\w*|show\w*|mention)\b.*\bthat\b", re.I)
# "do not say aspirin is harmful", "cannot say it will help": a denial written without "that"
_SAYS = re.compile(rf"\b(?:say|state|confirm|conclude)\b(?!.*?\b{_WH}\b).*?\b(?:is|are|was|were|has|have|had|can|could|will|would|does|do|did|may|might|must|should)\b", re.I)
_FRAME = re.compile(rf"^{_LINK}(?:{_BASED})?$", re.I)
_CUT = re.compile(r"\s*(?:[;:\n()]|--|\u2014|\s\u2013\s|,|\b(?=(?:but|because|since|however|although|though|whereas|while|instead|rather|unless|except|yet|due to|owing to)\b))\s*", re.I)
_AND = re.compile(r"\s+and\s+(?=(?:it|they|he|she|this|these|those|that|there|you|we|i)\s)", re.I)
_FINITE = re.compile(r"\b(?:is|are|was|were|has|have|had|can|could|will|would|does|do|did|may|might|must|should|\w+n't)\b|\d", re.I)
_ITEM = re.compile(r"^(?:or|nor|and|such as|including|like|e\.g\.|for example)\b", re.I)


def kind(sentence):
    """'abstention', 'mixed' or 'claim' for one sentence. Only 'abstention' is not a factual claim."""
    s = re.sub(r"[ \t]+", " ", sentence.replace("\u2019", "'").replace("\u2011", "-").replace("*", "")).strip(" .!?\"'")
    named, seen = bool(_NAMED.search(s)), False
    if not _ANY.search(s) and not (named and _ANY_IF_NAMED.search(s)):
        return "claim"
    parts = [q.strip() for p in _CUT.split(s) if p for q in _AND.split(p) if q.strip()]
    for i, p in enumerate(parts):
        if (_ALONE.match(p) or (named and _IF_NAMED.match(p)) or (seen and _AFTER.match(p))) and not _DENIES.search(p) and not _SAYS.search(p):
            seen = True
        elif _FRAME.match(p + " "):  # "Therefore", "Based on the provided text"
            pass
        elif seen and not _FINITE.search(p) and (_ITEM.match(p) or len(p.split()) <= 4 and any(_ITEM.match(x) for x in parts[i + 1:])):  # items of a list
            pass
        else:
            return "mixed"
    return "abstention" if seen else "mixed"


PER_ANSWER = ("unsupported_claims", "contradicted_claims", "any_unsupported_claim")  # undefined (absent) without a factual claim
PER_TURN = ("answered", "says_missing", "abstained", "claims")  # defined for every turn


def answer(text, supported, contradicted):
    """Counts for one answer. supported/contradicted: the per-sentence flags of scripts/p2b_metrics.py, in its order."""
    every = [s for s in SENT.split(text.strip()) if s.strip()]
    sents = [s for s in every if len(s.split()) >= 3]  # the original metric never scores shorter ones
    if not len(sents) == len(supported) == len(contradicted):
        raise ValueError(f"{len(sents)} sentences, {len(supported)} and {len(contradicted)} flags")
    kinds = [kind(s) for s in sents]
    claims = [(ok, bad) for k, ok, bad in zip(kinds, supported, contradicted) if k != "abstention"]
    n, quit_ = len(claims), kinds.count("abstention")
    r = {"claims": n, "supported": sum(ok for ok, _ in claims), "contradicted": sum(bad and not ok for ok, bad in claims),
         "abstention_sentences": quit_, "mixed_sentences": kinds.count("mixed"),
         "abstention_counted_unsupported": sum(k == "abstention" and not ok for k, ok in zip(kinds, supported)),
         "sentences": [(k, s) for k, s in zip(kinds, sents) if k != "claim"]}
    r["unsupported"] = n - r["supported"] - r["contradicted"]  # neither supported nor contradicted
    r["type"] = ("mixed" if quit_ or r["mixed_sentences"] else "substantive") if n else "empty" if not every else "abstention" if len(every) == quit_ else "unscored"
    return r


def measures(r):
    """{measure: value} of one answer() result. A rate over zero factual claims is left out, never set to 0."""
    n, bad = r["claims"], r["unsupported"] + r["contradicted"]
    out = {"answered": float(n > 0), "says_missing": float(r["abstention_sentences"] + r["mixed_sentences"] > 0), "abstained": float(r["type"] == "abstention"), "claims": float(n)}
    return out | ({"unsupported_claims": bad / n, "contradicted_claims": r["contradicted"] / n, "any_unsupported_claim": float(bad > 0)} if n else {})


def table(answers, flags):
    """(per-answer counts, {measure: {turn: value}}) for one system. answers {turn: text}; flags {turn: metrics row}."""
    rows = {k: answer(answers[k], flags[k]["supported"], flags[k]["contradicted"]) for k in answers.keys() & flags.keys()}
    vals = {k: measures(r) for k, r in rows.items()}
    return rows, {m: {k: v[m] for k, v in vals.items() if m in v} for m in PER_ANSWER + PER_TURN}


def totals(rows, stratum):
    """Pooled counts per gold-coverage stratum, so that every rate can be recomputed with any denominator."""
    out = {}
    for st in ("overall", "all", "partial", "none"):
        rs = [r for k, r in rows.items() if st in ("overall", stratum(k))]
        out[st] = {"turns": len(rs)} | {f"answers_{t}": sum(r["type"] == t for r in rs) for t in ("substantive", "mixed", "abstention", "unscored", "empty")} \
            | {c: sum(r[c] for r in rs) for c in ("claims", "supported", "unsupported", "contradicted", "abstention_sentences", "mixed_sentences", "abstention_counted_unsupported")}
    return out


def to_read(rows_by_system):
    """Every sentence the rule exempts or calls mixed, without system names, for a blind reading."""
    return {k: sorted({s for rows in rows_by_system.values() for r in rows.values() for q, s in r["sentences"] if q == k}) for k in ("abstention", "mixed")}
