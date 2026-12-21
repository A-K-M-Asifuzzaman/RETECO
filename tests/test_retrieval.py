import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from reteco.data import render, track1, track2, Topic
from reteco.retrieval.bm25 import BM25


def test_bm25_matches_gensim_official_scoring():
    from gensim.corpora import Dictionary
    from gensim.models import LuceneBM25Model
    from gensim.similarities import SparseMatrixSimilarity
    docs = ["a b b c", "a d", "b c c c d e", "e e a", "f"]; q = "b c c zzz a"
    tok = [x.split() for x in docs]; dic = Dictionary(tok); m = LuceneBM25Model(dictionary=dic, k1=0.9, b=0.4)
    ref = SparseMatrixSimilarity(m[[dic.doc2bow(t) for t in tok]], num_docs=5, num_terms=len(dic), normalize_queries=False,
                                 normalize_documents=False)[m[dic.doc2bow(q.split())]]
    idx, s = BM25(docs, str.split).search(q, 5)
    assert all(abs(ref[i] - x) < 1e-5 for i, x in zip(idx, s)) and list(s) == sorted(s, reverse=True)


def test_guidance_never_carries_gold_or_redacted_fields():
    with tempfile.TemporaryDirectory() as r:
        d = f"{r}/track1_tempo/x"; os.makedirs(d)
        json.dump({"id": "1", "query": "<p>q</p>", "gold_ids": ["x/deadbeef_0001.txt"]}, open(f"{d}/examples_train.jsonl", "w"))
        json.dump({"id": "1", "query_guidance": {"key_time_anchors": ["2017"], "query_temporal_signals": ["2017", "now"],
                   "retrieval_plan": [{"action": "find it", "step": 1, "gold_ids": ["x/deadbeef_0001.txt"]}],
                   "retrieval_reasoning": "SECRET", "quality_checks": ["SECRET"]},
                   "gold_passage_annotations": [{"doc_id": "x/deadbeef_0001.txt"}]}, open(f"{d}/guidance_train.jsonl", "w"))
        t = track1(r, "x", "train")[0]
        assert t.time == ["2017", "now"] and t.plan == ["find it"]
        s = render(t, "query_time") + render(t, "query_plan")
        assert "SECRET" not in s and "deadbeef" not in s


def test_step_comes_before_truncation():
    assert render(Topic("d", "1", "1", "QUERY", step="STEP"), "step_first").startswith("STEP")


def test_history_is_the_official_field_verbatim():
    with tempfile.TemporaryDirectory() as r:
        d = f"{r}/track2_recor/x"; os.makedirs(d)
        turn = lambda i, h: {"turn_id": i, "query": f"q{i}", "answer": f"a{i}", "conversation_history": h, "gold_doc_ids": ["g"]}
        json.dump([{"id": "c", "turns": [turn(1, "No previous conversation."), turn(2, "Turn 1: q1")]}], open(f"{d}/benchmark_train.json", "w"))
        a, b = track2(r, "x", "train")
        assert render(a, "history") == "q1" and render(b, "history") == "q2\n\nConversation History:\nTurn 1: q1"   # no "a1"


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("test_")]: f()
    print("ok")
