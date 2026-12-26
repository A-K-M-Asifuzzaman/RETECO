"""Descriptive evidence behind the Phase 2B selection (post hoc; nothing here feeds the decision; intervals unadjusted).
J2 completeness and J2 macro use the 1,668 turns with observed scores; everything else has 1,669.
usage: p2b_select_evidence.py --judge_dir DIR --metrics DIR --out file.json"""
import argparse, collections, json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from p2b_analyze import DIMS, conv, means, per_turn
from reteco.stats import paired_test

Q9, GR, Q4 = "S_qwen35_9b_P1", "S_granite42_8b_P1", "S_qwen35_4b_P1"
ap = argparse.ArgumentParser()
for x in ("judge_dir", "metrics", "out"): ap.add_argument(f"--{x}", required=True)


def ranks(x):
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inv]


def rho(x, y): return float(np.corrcoef(ranks(np.array(x)), ranks(np.array(y)))[0, 1])


if __name__ == "__main__":
    a = ap.parse_args()
    q = {(j, m, s): per_turn(True, m, s, f"{a.judge_dir}/{j}", None) for j in ("J1", "J2") for m in ["macro", *DIMS] for s in (Q9, GR, Q4)}
    q |= {("metric", m, s): per_turn(False, m, s, None, a.metrics) for m in ("nli_support", "nli_contradicted", "rougeL", "bertscore", "words") for s in (Q9, GR, Q4)}
    out = {"means": {" ".join(k): means(v) for k, v in q.items()}}
    W = {s: q["metric", "words", s] for s in (Q9, GR, Q4)}
    depth = lambda k: min(int(k[1].rsplit("_turn_", 1)[1]), 5)
    jobs = {}
    for (j, m, s) in q:
        if s != GR:
            k = [i for i in q[j, m, GR] if i in q[j, m, s]]
            jobs[j, m, s, "all"] = ({i: q[j, m, GR][i] for i in k}, {i: q[j, m, s][i] for i in k})
            if m == "macro":
                kk = [i for i in k if W[GR][i] <= W[s][i]]
                jobs[j, m, s, "granite_not_longer"] = ({i: q[j, m, GR][i] for i in kk}, {i: q[j, m, s][i] for i in kk})
    with ProcessPoolExecutor(5) as ex:
        t = dict(zip(jobs, ex.map(paired_test, *zip(*jobs.values()), [conv] * len(jobs), ["domain"] * len(jobs))))
    out["granite_minus"] = {" | ".join(k): {x: v[x] for x in ("delta", "ci95", "n_topics")} for k, v in t.items()}
    out["judge_agreement"], out["by_group"], out["length"] = {}, {}, {}
    for s in (Q9, GR, Q4):
        k = [i for i in q["J1", "macro", s] if i in q["J2", "macro", s]]
        x, y = ([q[j, "macro", s][i] for i in k] for j in ("J1", "J2"))
        out["judge_agreement"][s] = {"spearman_turn_macro": rho(x, y), "J1_at_max": float(np.mean(np.array(x) == 1)), "J2_at_max": float(np.mean(np.array(y) == 1))}
    for s in (Q9, Q4):
        k = [i for i in q["J2", "macro", GR] if i in q["J2", "macro", s]]
        d = {j: np.array([q[j, "macro", GR][i] - q[j, "macro", s][i] for i in k]) for j in ("J1", "J2")}; dw = np.array([W[GR][i] - W[s][i] for i in k], float)
        both = (np.abs(d["J1"]) > 1e-9) & (np.abs(d["J2"]) > 1e-9)
        out["judge_agreement"][f"granite - {s}"] = {"spearman_of_differences": rho(d["J1"], d["J2"]), "turns_both_nonzero": int(both.sum()), "same_direction": float(np.mean((d["J1"] > 0)[both] == (d["J2"] > 0)[both])),
            **{f"{j}_win_tie_loss": [int((v > 1e-9).sum()), int((np.abs(v) <= 1e-9).sum()), int((v < -1e-9).sum())] for j, v in d.items()}}
        for j in d:
            A = np.c_[np.ones(len(dw)), dw]; b = np.linalg.lstsq(A, d[j], rcond=None)[0]
            out["length"][f"{j} granite - {s}"] = {"mean_word_gap": float(dw.mean()), "spearman_gap_vs_length_gap": rho(d[j], dw), "ols_gap_at_equal_length": float(b[0]), "ols_per_10_words": float(10 * b[1])}
            g = collections.defaultdict(list)
            for i, v in zip(k, d[j]): g[i[0]].append(v); g[f"T{depth(i)}" + ("+" if depth(i) == 5 else "")].append(v)
            out["by_group"][f"{j} granite - {s}"] = {x: [round(float(np.mean(v)), 4), len(v)] for x, v in sorted(g.items())}
    json.dump(out, open(a.out, "w"), indent=1)
