"""Memory-light BM25 that reproduces the official starter-kit scores (pyserini analyzer + gensim LuceneBM25Model).

The official baseline keeps every token list in Python objects (11.8 GB peak). This keeps one sparse tf matrix per domain.
Formula, as in gensim: w(t, x) = idf(t) * tf / (tf + k1 * (1 - b + b * |x| / avgdl)), idf = ln((N + 1) / (df + 0.5)).
Official scoring weights the QUERY with the same function (|x| = in-vocabulary query length), i.e. query-side BM25.
"""
from __future__ import annotations

import json
import os
from array import array
from collections import Counter

import numpy as np
import scipy.sparse as sp


def analyzer():
    from pyserini import analysis                      # needs JAVA_HOME / JVM_PATH
    return analysis.Analyzer(analysis.get_lucene_analyzer()).analyze


class BM25:
    def __init__(self, texts: list[str], analyze, cache: str | None = None, k1: float = 0.9, b: float = 0.4):
        self.analyze, self.k1, self.b = analyze, k1, b
        if cache and os.path.exists(f"{cache}/vocab.json"):
            tf, self.vocab = sp.load_npz(f"{cache}/tf.npz"), json.load(open(f"{cache}/vocab.json"))
            assert tf.shape[0] == len(texts), f"stale index {cache}"
        else:
            self.vocab, ptr, col, val = {}, array("q", [0]), array("i"), array("f")
            for x in texts:
                for t, n in Counter(analyze(x)).items():
                    col.append(self.vocab.setdefault(t, len(self.vocab))); val.append(n)
                ptr.append(len(col))
            tf = sp.csr_matrix((np.frombuffer(val, "f4"), np.frombuffer(col, "i4"), np.frombuffer(ptr, "i8")),
                               shape=(len(texts), len(self.vocab)))
            if cache:
                os.makedirs(cache, exist_ok=True)
                sp.save_npz(f"{cache}/tf.npz", tf, compressed=False)
                json.dump(self.vocab, open(f"{cache}/vocab.json", "w"))      # written last: marks the index complete
        n, dl = tf.shape[0], np.asarray(tf.sum(1)).ravel()
        self.avgdl = dl.sum() / n
        self.idf = np.log(n + 1.0) - np.log(np.bincount(tf.indices, minlength=tf.shape[1]) + 0.5)
        w = tf.data.astype("f8")
        norm = np.repeat(k1 * (1 - b + b * dl / self.avgdl), np.diff(tf.indptr))
        tf.data = (self.idf[tf.indices] * w / (w + norm)).astype("f4")
        self.W = tf.tocsc()

    def search(self, query: str, k: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        bow = {self.vocab[t]: n for t, n in Counter(self.analyze(query)).items() if t in self.vocab}
        if not bow:
            return np.arange(min(k, self.W.shape[0])), np.zeros(min(k, self.W.shape[0]))
        t, f = np.fromiter(bow.keys(), "i8"), np.fromiter(bow.values(), "f8")
        q = self.idf[t] * f / (f + self.k1 * (1 - self.b + self.b * f.sum() / self.avgdl))
        s = np.asarray(self.W[:, t] @ q).ravel()
        k = min(k, len(s))
        c = np.flatnonzero(s >= np.partition(s, len(s) - k)[len(s) - k])     # keep ties at the cut: order = corpus order
        c = c[np.argsort(-s[c], kind="stable")][:k]
        return c, s[c]
