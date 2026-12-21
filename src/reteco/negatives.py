"""Constraint-typed negative mining (TRAIN split only; proposal §6.3). Document ids are only used as keys.

Types per topic x (requirement r):
  QH   query-proximal hard negatives: top non-gold of the first-stage pool (standard control)
  NM   positive-proximal near-misses: non-gold pool docs with max_g cos(e(d), e(g)) >= rho_dom (null-calibrated p99)
  TEMP near-misses whose explicit time intervals are disjoint from the need's intervals (Track 1)
  SIB  gold of a sibling requirement that is not gold for r (1b steps / Track 2 turns)
  CTX  (Track 2) non-gold docs ranked high for the *unresolved* current turn (turn-only view)
  RND  random corpus documents
"""
from __future__ import annotations

import numpy as np

from .temporal import disjoint, intervals


def calibrate_rho(E: np.ndarray, gold_rows: list[list[int]], pct: float = 99.0, seed: int = 0) -> float:
    """p-th percentile of max_g cos(e(random doc), e(g)) over the domain's gold sets."""
    rng = np.random.default_rng(seed)
    rand = E[rng.integers(0, len(E), 2000)]
    null = [(rand[rng.integers(0, 2000, 200)] @ E[g].T).max(1) for g in gold_rows if g]
    return float(np.percentile(np.concatenate(null), pct))


def mine(pool: list[str], gold: set[str], sib_gold: set[str], ctx_pool: list[str], pos: dict[str, int], E: np.ndarray,
         rho: float, q_intervals: list[tuple[int, int]], doc_text: dict[str, str], rng: np.random.Generator,
         n_corpus: int, ids: list[str], cap: int = 30) -> dict[str, list[str]]:
    neg = [d for d in pool if d not in gold]
    G = E[[pos[g] for g in gold if g in pos]]
    prox = (E[[pos[d] for d in neg]] @ G.T).max(1) if neg and len(G) else np.zeros(len(neg))
    nm = [d for d, p in sorted(zip(neg, prox), key=lambda x: -x[1]) if p >= rho]
    out = {"QH": neg[:cap], "NM": nm[:cap]}
    out["TEMP"] = [d for d in nm if disjoint(q_intervals, intervals(doc_text[d]))][:cap] if q_intervals else []
    out["SIB"] = sorted(sib_gold - gold)[:cap]
    out["CTX"] = [d for d in ctx_pool if d not in gold][:cap]
    r = rng.integers(0, n_corpus, cap * 2)
    out["RND"] = [ids[i] for i in r if ids[i] not in gold][:cap]
    out["_prox_nm_min"] = [float(rho)]
    return out
