import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.stats import holm, paired_test


def test_paired_test_detects_shift_and_null():
    a = {("d1", f"q{i}"): 0.5 + 0.1 for i in range(40)} | {("d2", f"q{i}"): 0.3 + 0.1 for i in range(40)}
    b = {k: v - 0.1 for k, v in a.items()}
    r = paired_test(a, b, n=2000)
    assert abs(r["delta"] - 0.1) < 1e-9 and r["ci95"][0] > 0.09 and r["p_randomization"] < 0.01
    same = paired_test(a, dict(a), n=500)
    assert same["delta"] == 0 and same["p_randomization"] == 1.0


def test_holm():
    assert holm({"a": 0.001, "b": 0.02, "c": 0.04}) == {"a": True, "b": True, "c": True}
    assert holm({"a": 0.001, "b": 0.03, "c": 0.04}) == {"a": True, "b": False, "c": False}


if __name__ == "__main__":
    test_paired_test_detects_shift_and_null(); test_holm(); print("ok")
