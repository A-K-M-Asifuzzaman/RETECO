"""Rule-based temporal expression -> year-interval extraction (explicit expressions only).

ponytail: regex over years, ranges, decades and centuries; relative expressions ("recently", "after the war") are left to
the LLM state constructor. Precision is measured on a manually labelled sample before TEMP negatives are trusted.
"""
from __future__ import annotations

import re

_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
        "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
        "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "twenty-first": 21}
_Y = r"(1[0-9]{3}|20[0-9]{2})"
RANGE = re.compile(rf"\b{_Y}\s*(?:-|–|—|to|until|through)\s*{_Y}\b")
DECADE = re.compile(r"\b((?:1[0-9]{2}|20[0-9])0)'?s\b")
CENT = re.compile(r"\b(?:(early|mid|late)[- ])?(\d{1,2})(?:st|nd|rd|th)[- ]century\b|\b(?:(early|mid|late)[- ])?("
                  + "|".join(_ORD) + r")[- ]century\b", re.I)
YEAR = re.compile(rf"\b{_Y}\b")


def intervals(text: str) -> list[tuple[int, int]]:
    """All explicit time intervals mentioned in text, as inclusive (start_year, end_year)."""
    out, used = [], []
    for m in RANGE.finditer(text):
        a, b = int(m.group(1)), int(m.group(2))
        if a <= b:
            out.append((a, b)); used.append(m.span())
    for m in DECADE.finditer(text):
        a = int(m.group(1)); out.append((a, a + 9)); used.append(m.span())
    for m in CENT.finditer(text):
        part = (m.group(1) or m.group(3) or "").lower()
        n = int(m.group(2)) if m.group(2) else _ORD[m.group(4).lower()]
        a, b = (n - 1) * 100, (n - 1) * 100 + 99
        a, b = {"early": (a, a + 33), "mid": (a + 33, a + 66), "late": (a + 66, b)}.get(part, (a, b))
        out.append((a, b)); used.append(m.span())
    for m in YEAR.finditer(text):
        if not any(s <= m.start() < e for s, e in used):
            y = int(m.group(1)); out.append((y, y))
    return out


def disjoint(query: list[tuple[int, int]], doc: list[tuple[int, int]], tol: int = 5) -> bool:
    """True if the document mentions time and none of its intervals comes within `tol` years of any query interval."""
    if not query or not doc:
        return False
    return all(d1 < q0 - tol or d0 > q1 + tol for q0, q1 in query for d0, d1 in doc)


if __name__ == "__main__":
    t = "During the 1990s and from 1914 to 1918, in the late 19th century, and in 2021; the eighteenth century."
    got = intervals(t)
    assert (1990, 1999) in got and (1914, 1918) in got and (1866, 1899) in got and (2021, 2021) in got and (1700, 1799) in got, got
    assert (1914, 1914) not in got  # range endpoints are not double-counted as single years
    assert disjoint([(2015, 2020)], [(1850, 1860)]) and not disjoint([(2015, 2020)], [(2018, 2018)]) and not disjoint([], [(1900, 1900)])
    print("ok", got)
