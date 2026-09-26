"""Evaluation for RETECO runs: official pytrec_eval metrics plus the three aggregation schemes in use.

Aggregations (all reported, because the RETECO documents use all three):
  domain_macro : mean over domains of the per-domain topic mean      (starter-kit tables, TEMPO/RECOR papers)
  topic_macro  : mean over all topics pooled across domains         (FAQ: "macro-averaged over topics")
  query_macro  : 1b only - steps averaged within their query, then over queries (evaluation page)
Topic ids are keyed by (domain, topic_id): Track 2 ids collide across domains.
"""
from __future__ import annotations

import collections
import json
import os
from statistics import mean

import pytrec_eval

MEASURES = {"ndcg_cut.5,10,100", "map_cut.10", "recall.5,10,20,100", "recip_rank", "P.10"}
KEYS = {"ndcg_cut_10": "nDCG@10", "ndcg_cut_5": "nDCG@5", "ndcg_cut_100": "nDCG@100", "map_cut_10": "MAP@10",
        "recall_5": "R@5", "recall_10": "R@10", "recall_20": "R@20", "recall_100": "R@100",
        "recip_rank": "MRR", "P_10": "P@10"}


def read_qrels(path: str) -> dict[str, dict[str, int]]:
    q = collections.defaultdict(dict)
    for ln in open(path):
        if ln.strip():
            t, _, d, r = ln.split()
            q[t][d] = int(r)
    return dict(q)


def read_run(path: str) -> dict[str, dict[str, float]]:
    """TREC run -> {topic: {doc: score}}, read exactly like the official snippet (the SCORE column decides order;
    pytrec_eval breaks score ties by doc id). Duplicate doc ids keep their first occurrence (official rule).
    Our own writers therefore always emit strictly decreasing scores (see write_run)."""
    run = collections.defaultdict(dict)
    for ln in open(path):
        if ln.strip():
            t, _, d, _rank, score, _ = ln.split()
            run[t].setdefault(d, float(score))
    return dict(run)


def write_run(path: str, ranked: dict[str, list[str]], tag: str, depth: int = 1000) -> None:
    """Write rankings with strictly decreasing scores so no evaluator can reorder ties."""
    with open(path, "w") as f:
        for t, docs in ranked.items():
            for i, d in enumerate(docs[:depth]):
                f.write(f"{t}\tQ0\t{d}\t{i + 1}\t{depth - i}\t{tag}\n")


def per_topic(qrels: dict, run: dict) -> dict[str, dict[str, float]]:
    """Per-topic metrics; topics missing from the run score 0 (official rule)."""
    ev = pytrec_eval.RelevanceEvaluator(qrels, MEASURES).evaluate({t: run.get(t, {"__none__": 0.0}) for t in qrels})
    return {t: {KEYS[k]: v for k, v in m.items() if k in KEYS} for t, m in ev.items()}


def aggregate(per_domain: dict[str, dict[str, dict[str, float]]], step_parent: dict | None = None) -> dict:
    metrics = sorted({m for d in per_domain.values() for t in d.values() for m in t})
    out = {"domain_macro": {m: mean(mean(t[m] for t in d.values()) for d in per_domain.values()) for m in metrics},
           "topic_macro": {m: mean(t[m] for d in per_domain.values() for t in d.values()) for m in metrics},
           "n_topics": sum(len(d) for d in per_domain.values()), "n_domains": len(per_domain)}
    if step_parent:
        by_q = collections.defaultdict(list)
        for dom, d in per_domain.items():
            for t, m in d.items():
                by_q[(dom, step_parent[t])].append(m)
        out["query_macro"] = {m: mean(mean(s[m] for s in steps) for steps in by_q.values()) for m in metrics}
    return {k: ({m: round(v, 5) for m, v in x.items()} if isinstance(x, dict) else x) for k, x in out.items()}


def turn_bucket(topic: str) -> str:
    t = int(topic.rsplit("_turn_", 1)[1])
    return "T5+" if t >= 5 else f"T{t}"


def by_turn(per_domain: dict) -> dict[str, float]:
    b = collections.defaultdict(list)
    for d in per_domain.values():
        for t, m in d.items():
            b[turn_bucket(t)].append(m["nDCG@10"])
    return {k: round(mean(v), 5) for k, v in sorted(b.items())} | {f"n_{k}": len(v) for k, v in sorted(b.items())}


def temporal_diagnostics(per_query_top: dict[str, list[str]], qrels: dict, periods: dict[str, list[set]], ndcg: dict) -> dict:
    """Offline proxies of the Track 1 diagnostics (qrels as temporal-relevance oracle, steps as periods),
    identical to starter_kit/ir_metrics.py. On the hidden test these come from the organizers' LLM judge."""
    from math import log2
    tp, tr, tc, fc = [], [], [], []
    for q, top in per_query_top.items():
        top = top[:10]
        g = {d for d, r in qrels[q].items() if r > 0}
        w = [1 / log2(i + 2) for i in range(len(top))]
        tp.append(sum(wi for wi, d in zip(w, top) if d in g) / sum(w) if top else 0.0)
        tr.append(sum(d in g for d in top) / len(top) if top else 0.0)
        if periods.get(q):
            c = sum(bool(set(top) & p) for p in periods[q]) / len(periods[q])
            tc.append(c)
            if c == 1.0:
                fc.append(ndcg[q])
    return {"TP@10": round(mean(tp), 5), "TR@10": round(mean(tr), 5), "TC@10": round(mean(tc), 5),
            "nDCG|FC@10": round(mean(fc), 5) if fc else 0.0, "n_full_coverage": len(fc)}
