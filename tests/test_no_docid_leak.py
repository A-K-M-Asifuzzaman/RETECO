"""Every model-facing input built from the real release must be free of document ids."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.data import assert_no_doc_ids, render, track1, track2

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "reteco_v1.1")


def test_patterns():
    for bad in ["see drones_ex_3025_google_neg_97", "x drones_ex_3025_doc_0 y", "bitcoin/45eff6bd_1297.txt"]:
        try:
            assert_no_doc_ids(bad); raise AssertionError(bad)
        except ValueError:
            pass
    assert_no_doc_ids("the doc_0 of 2017 in bitcoin")


def test_real_inputs_clean():
    if not os.path.isdir(ROOT):
        return
    n = 0
    for dom in os.listdir(f"{ROOT}/track1_tempo"):
        for sp in ("train", "dev"):
            for t in track1(ROOT, dom, sp) + track1(ROOT, dom, sp, steps=True):
                render(t, "query_step" if t.step else "query"); n += 1
    for dom in os.listdir(f"{ROOT}/track2_recor"):
        for sp in ("train", "dev"):
            for t in track2(ROOT, dom, sp):
                render(t, "history"); render(t, "history_questions"); n += 1
    assert n == 1730 + 3976 + 2971, n


if __name__ == "__main__":
    test_patterns(); test_real_inputs_clean(); print("ok")
