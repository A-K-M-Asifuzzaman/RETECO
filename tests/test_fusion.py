import json, os, random, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [f"{HERE}/../src", f"{HERE}/../scripts"]
from fuse_cv import fuse, macro, ndcg
from reteco.evaluation import per_topic


def test_fast_ndcg_equals_pytrec_eval():
    r = random.Random(0)
    for _ in range(200):
        docs = [f"d{i}" for i in range(40)]; top = r.sample(docs, 25); gold = set(r.sample(docs, r.randint(1, 14)))
        ref = per_topic({"q": {g: 1 for g in gold}}, {"q": {d: 100.0 - i for i, d in enumerate(top)}})["q"]["nDCG@10"]
        assert abs(ndcg(top, gold) - ref) < 1e-9


def test_fuse_and_domain_macro():
    assert fuse([["a", "b"], ["b", "c"]], (1.0, 1.0))[0] == "b" and fuse([["a", "b"], ["c"]], (1.0, 0.0)) == ["a", "b"]
    assert macro([("x", 1), ("x", 2), ("y", 1)], {("x", 1): 1, ("x", 2): 0, ("y", 1): 1}) == 0.75      # domains count equally


def test_apply_needs_no_labels():
    """Frozen weights must be applicable to the hidden test: run `apply` on a data directory that has no qrels or task files."""
    with tempfile.TemporaryDirectory() as t:
        os.makedirs(f"{t}/data/reteco_v1.1/track1_tempo/x"); os.makedirs(f"{t}/r/track1_tempo/x")
        open(f"{t}/r/track1_tempo/x/run_v_test.trec", "w").write("q Q0 d1 1 2.0 t\nq Q0 d2 2 1.0 t\n")
        json.dump({"sub": "1a", "name": "f", "inputs": ["r:v"], "weights": [1.0]}, open(f"{t}/f.json", "w"))
        subprocess.run([sys.executable, f"{HERE}/../scripts/fuse_cv.py", "apply", "--config", "./f.json", "--split", "test"], cwd=t, check=True)
        assert [l.split()[2] for l in open(f"{t}/track1_tempo/x/run_f_test.trec")] == ["d1", "d2"]


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("test_")]: f()
    print("ok")
