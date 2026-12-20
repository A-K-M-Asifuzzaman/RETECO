"""Print every Phase 1A results table as Markdown, read from recorded JSON (nothing is typed by hand). Missing inputs are skipped."""
import json, os
R = "results/phase1a"; L = lambda p: json.load(open(f"{R}/{p}")) if os.path.exists(f"{R}/{p}") else None
ci = lambda d: f"{d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['p_randomization']:.4f}"
dm = lambda e, k, m="nDCG@10": f"{e[k]['domain_macro'][m]:.4f}"
print("### Query views, train\n\n| View | BM25 nDCG@10 | BM25 R@100 | BGE nDCG@10 | BGE R@100 |\n|---|---:|---:|---:|---:|")
b, g = L("bm25/eval_train.json"), L("bge/eval_train.json")
for k in b: print(f"| {k} | {dm(b, k)} | {dm(b, k, 'R@100')} | {dm(g, k)} | {dm(g, k, 'R@100')} |")
print("\n### Paired tests, train\n\n| Comparison | Difference [95% CI] | p |\n|---|---:|---:|")
for f in sorted(os.listdir(f"{R}/cmp_train")):
    d = L(f"cmp_train/{f}"); print(f"| {f[:-5]} | {ci(d.get('domain', d))} |")
print("\n### Fusion, train\n\n| Sub-track | Stage | Out-of-fold nDCG@10 | Full-train weights | R@100 |\n|---|---|---:|---|---:|")
for s in ("1a", "1b", "2a"):
    for n, p in (("first stage", f"first_stage/{s}_fs.json"), ("with reranker", f"final/{s}_final.json")):
        if d := L(p): print(f"| {s} | {n} | {d['oof_nDCG@10']:.4f} | {d['weights']} | {d['R@100']:.4f} |")
print("\n### Oracle reranking, train\n\n| Run | Sub-track | nDCG@10 | Perfect rerank of top 100 | Lost to recall | Lost to ranking |\n|---|---|---:|---:|---:|---:|")
for n, p in (("first stage", "bottleneck_first_stage.json"), ("with reranker", "bottleneck_final.json")):
    for s, v in (L(p) or {}).items(): a = v["all"]; print(f"| {n} | {s} | {a['ndcg']:.4f} | {a['oracle@100']:.4f} | {a['loss_recall@100']:.4f} | {a['loss_ranking@100']:.4f} |")
print("\n### Violation headroom, train\n\n| Run | Sub-track | Type | Share of top-10 errors | Gain if removed | Rank-matched random removal | Excess [95% CI] |\n|---|---|---|---:|---:|---:|---:|")
for n in ("first_stage", "final"):
    for s in ("1a", "1b", "2a"):
        for k, v in ((L(f"headroom/{s}_{n}.json") or {}).get("types") or {}).items():
            print(f"| {n} | {s} | {k} | {v['share_of_fp@10']:.1%} | {v['oracle_gain']:+.4f} | {v['random_control_gain']:+.4f} | {v['excess']:+.4f} [{v['excess_ci95'][0]:+.4f}, {v['excess_ci95'][1]:+.4f}] |")
if L("final/eval_dev.json"):
    print("\n### Dev, single look\n\n| Sub-track | System | nDCG@10 | R@10 | R@100 | MRR |\n|---|---|---:|---:|---:|---:|")
    e = {"Official BM25": ("bm25_repro", ""), "First stage": ("first_stage", "_fs"), "Reranker alone": ("rerank", "_rr"), "Final": ("final", "_final")}
    for s in ("1a", "1b", "2a"):
        for n, (d, x) in e.items(): v = L(f"{d}/eval_dev.json"); k = ("2a_hist" if s == "2a" and not x else s + x); print(f"| {s} | {n} | " + " | ".join(dm(v, k, m) for m in ("nDCG@10", "R@10", "R@100", "MRR")) + " |")
    h = L("cmp_dev/holm.json"); print("\n| Dev comparison | Difference [95% CI] | p | Significant after Holm |\n|---|---:|---:|---|")
    for k in h: print(f"| {k} | {ci(L(f'cmp_dev/{k}.json')['domain'])} | {'yes' if h[k] else 'no'} |")
