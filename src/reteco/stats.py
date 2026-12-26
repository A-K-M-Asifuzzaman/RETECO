"""Paired significance for RETECO comparisons.

Unit = topic; resampling unit = cluster (1b: parent query, Track 2: conversation, else the topic itself),
stratified by domain so the statistic can be the official-style domain-macro mean (or topic-macro).
"""
from __future__ import annotations

import collections

import numpy as np


def _stat(diffs_by_dom: dict[str, list[np.ndarray]], macro: str) -> float:
    if macro == "domain":
        return float(np.mean([np.concatenate(cl).mean() for cl in diffs_by_dom.values()]))
    return float(np.concatenate([c for cl in diffs_by_dom.values() for c in cl]).mean())


def _group(a: dict, b: dict, cluster_of) -> dict[str, list[np.ndarray]]:
    """a, b: {(domain, topic): score}. Returns {domain: [array of per-topic diffs for each cluster]}."""
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for (dom, t), va in a.items():
        g[dom][cluster_of(dom, t)].append(va - b[(dom, t)])
    return {d: [np.array(v) for v in cl.values()] for d, cl in g.items()}


def paired_test(a: dict, b: dict, cluster_of=lambda d, t: t, macro: str = "domain",
                n: int = 10000, seed: int = 0) -> dict:
    """Clustered stratified bootstrap CI and sign-flip randomization p-value for mean(a) - mean(b)."""
    assert a.keys() == b.keys(), "systems must be scored on identical topics"
    rng = np.random.default_rng(seed)
    g = _group(a, b, cluster_of)
    obs = _stat(g, macro)
    boots, flips = np.empty(n), np.empty(n)
    for i in range(n):
        boots[i] = _stat({d: [cl[j] for j in rng.integers(0, len(cl), len(cl))] for d, cl in g.items()}, macro)
        flips[i] = _stat({d: [c * s for c, s in zip(cl, rng.choice((-1.0, 1.0), len(cl)))] for d, cl in g.items()}, macro)
    all_d = np.concatenate([c for cl in g.values() for c in cl])
    return {"delta": obs, "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
            "lower95_one_sided": float(np.percentile(boots, 5)),  # non-inferiority bound (docs/phase2c/EXECUTION_PLAN.md)
            "p_randomization": float((np.sum(np.abs(flips) >= abs(obs)) + 1) / (n + 1)),
            "p_less": float((np.sum(flips <= obs) + 1) / (n + 1)),  # one-sided sign-flip p for mean(a) < mean(b)
            "cohens_dz": float(all_d.mean() / all_d.std(ddof=1)) if all_d.std(ddof=1) > 0 else 0.0,
            "n_topics": int(all_d.size), "n_clusters": sum(len(cl) for cl in g.values()), "macro": macro}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm-Bonferroni: returns {name: reject_null}."""
    order = sorted(pvals, key=pvals.get)
    out, m, still = {}, len(order), True
    for i, k in enumerate(order):
        still = still and pvals[k] <= alpha / (m - i)
        out[k] = still
    return out
