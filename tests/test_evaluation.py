import math, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.evaluation import aggregate, per_topic, read_run, write_run


def test_ndcg_and_aggregations():
    qrels = {"q1": {"a": 1, "b": 1}, "q2": {"c": 1}, "q3": {"d": 1}}
    run = {"q1": {"x": 3.0, "a": 2.0, "b": 1.0}, "q2": {"c": 1.0}}           # q3 missing -> scores 0
    m = per_topic(qrels, run)
    idcg = 1 + 1 / math.log2(3)
    assert abs(m["q1"]["nDCG@10"] - (1 / math.log2(3) + 1 / math.log2(4)) / idcg) < 1e-9
    assert m["q2"]["nDCG@10"] == 1.0 and m["q3"]["nDCG@10"] == 0.0
    agg = aggregate({"d1": {"q1": m["q1"], "q2": m["q2"]}, "d2": {"q3": m["q3"]}},
                    step_parent={"q1": "Q", "q2": "Q", "q3": "R"})
    assert abs(agg["domain_macro"]["nDCG@10"] - ((m["q1"]["nDCG@10"] + 1) / 2 + 0) / 2) < 1e-5
    assert abs(agg["topic_macro"]["nDCG@10"] - (m["q1"]["nDCG@10"] + 1) / 3) < 1e-5
    assert abs(agg["query_macro"]["nDCG@10"] - ((m["q1"]["nDCG@10"] + 1) / 2) / 2) < 1e-5


def test_run_roundtrip_keeps_order_and_drops_duplicates():
    with tempfile.NamedTemporaryFile("w+", suffix=".trec", delete=False) as f:
        path = f.name
    write_run(path, {"q": ["a", "b", "c"]}, "t")
    open(path, "a").write("q\tQ0\ta\t4\t0.5\tt\n")                         # duplicate doc id
    r = read_run(path)["q"]
    assert list(sorted(r, key=r.get, reverse=True)) == ["a", "b", "c"] and r["a"] == 1000


if __name__ == "__main__":
    test_ndcg_and_aggregations(); test_run_roundtrip_keeps_order_and_drops_duplicates(); print("ok")
