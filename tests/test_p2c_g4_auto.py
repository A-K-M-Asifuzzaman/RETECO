"""scripts/p2c_g4.py on made-up sentences: the wording groups, the nesting, the ambiguous cases and the numeric gate rule. CPU, seconds."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts"]
from p2c_g4 import LISTS, agreement, category, hit, numeric  # noqa: E402

FACT = "Copper melts at 1085 degrees. "
strict = ["I don\u2019t have enough information to answer that.", "I don't have enough information to answer.", "The provided evidence is insufficient.", "I cannot determine this from the available context.",
          "There is not enough evidence to conclude.", "The passages do not contain enough data to answer.", "We do not have sufficient evidence for this."]
for s in strict:
    assert all(hit(FACT + s, n) for n in LISTS), s
    assert category(FACT + s) == "refusal_with_context", s
    assert category("Yes, it does. " + s) == "ambiguous", s  # an answer and a refusal
first = {"cannot": ["We cannot say how fast it is.", "The date cannot be determined from this."], "no_evidence": ["There is no information about price.", "None of the passages say why."],
         "any_remark": ["The passages do not specify the size.", "The size is not specified in the text.", "The retrieved documents do not establish this."]}
for n, ss in first.items():  # each phrase starts to count at its own list, and at every wider one
    for s in ss:
        assert [hit(FACT + s, m) for m in LISTS] == [LISTS.index(m) >= LISTS.index(n) for m in LISTS], s
        assert category(FACT + s) == ("partial_remark" if n == "any_remark" else "ambiguous"), s
for s in ("I don't know.", "It is unclear whether this holds."):
    assert not hit(FACT + s, "any_remark") and category(FACT + s) == "ambiguous", s
for s in ("It does not rust.", "You cannot weld it cold.", "There is no cure.", "No, copper is not magnetic."):
    assert not hit(FACT + s, "any_remark") and category(FACT + s) == "substantive", s
assert category("The passages do not explain this. I do not have enough information to answer.") == "full_refusal"
assert numeric({"all": 7 / 53, "none": 20 / 45})["both"] and not numeric({"all": 8 / 53, "none": 20 / 45})["both"] and not numeric({"all": 0.0, "none": 0.0})["both"]
assert agreement({1: True, 2: True, 3: False, 4: False}, {1: True, 2: False, 3: True, 4: False}) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1, "precision": 0.5, "recall": 0.5}
print("test_p2c_g4_auto: ok")
