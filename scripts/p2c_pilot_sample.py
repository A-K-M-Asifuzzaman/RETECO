"""Phase 2C pilot sample (fold 0 only; CPU; deterministic).

120 generation turns: every domain (11 per domain, 10 for the smallest), and within a domain a round-robin over the
cells (gold coverage of the top 5: none/partial/all) x (turn depth T1..T5+), turns shuffled within a cell with a fixed
seed. 40 judge turns: a subset of the 120, 3-4 per domain, round-robin over coverage. Gold ids enter only through the
coverage strata (train fold 0, design data); no model input changes.
Writes results/phase2c/pilot_generate.json, pilot_judge.json (lists of "domain/turn_id") and pilot_sample_summary.json.
usage: p2c_pilot_sample.py --data data/reteco_v1.1"""
import argparse, collections, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = f"{HERE}/.."; sys.path.insert(0, f"{ROOT}/src")
from reteco.gen import fold_of, load_turns  # noqa: E402

SEED, N_GEN, N_JUDGE = 20271222, 120, 40


def depth(turn_id: int) -> str:
    return f"T{min(turn_id, 5)}" + ("+" if turn_id >= 5 else "")


def round_robin(cells: dict, k: int, rng: random.Random) -> list:
    pools = {c: rng.sample(v, len(v)) for c, v in sorted(cells.items())}
    out = []
    while len(out) < k and any(pools.values()):
        for c in sorted(pools):
            if pools[c] and len(out) < k:
                out.append(pools[c].pop())
    return out


def quotas(sizes: dict, n: int) -> dict:
    """Near-equal per domain; the remainder goes to the largest domains."""
    q = {d: n // len(sizes) for d in sizes}
    for d in sorted(sizes, key=lambda d: (-sizes[d], d))[: n - sum(q.values())]:
        q[d] += 1
    return q


def summary(keys, info):
    c = lambda f: dict(sorted(collections.Counter(f(info[k]) for k in keys).items()))
    return {"turns": len(keys), "conversations": len({(info[k]["domain"], info[k]["conv"]) for k in keys}),
            "domain": c(lambda x: x["domain"]), "depth": c(lambda x: x["depth"]), "coverage": c(lambda x: x["stratum"])}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
    folds = json.load(open(f"{ROOT}/configs/folds_train_v1.json"))
    strata = json.load(open(f"{ROOT}/results/phase2c/evidence/train_oof_strata.json"))
    info = {}
    for d in sorted(os.listdir(f"{a.data}/track2_recor")):
        for t in load_turns(a.data, d, "train"):
            if fold_of(folds, t) == 0:
                k = f"{d}/{t.tid}"
                info[k] = {"domain": d, "conv": t.conv, "depth": depth(t.turn_id), "stratum": strata[k]["stratum"]}
    rng = random.Random(SEED)
    by_dom = collections.defaultdict(list)
    for k, v in info.items():
        by_dom[v["domain"]].append(k)
    gen, judge = [], []
    qg = quotas({d: len(v) for d, v in by_dom.items()}, N_GEN)
    for d in sorted(by_dom):
        cells = collections.defaultdict(list)
        for k in sorted(by_dom[d]):
            cells[(info[k]["stratum"], info[k]["depth"])].append(k)
        gen += round_robin(cells, qg[d], rng)
    qj = quotas({d: qg[d] for d in by_dom}, N_JUDGE)
    for d in sorted(by_dom):
        cells = collections.defaultdict(list)
        for k in sorted(x for x in gen if info[x]["domain"] == d):
            cells[info[k]["stratum"]].append(k)
        judge += round_robin(cells, qj[d], rng)
    gen, judge = sorted(gen), sorted(judge)
    assert len(gen) == N_GEN and len(judge) == N_JUDGE and set(judge) <= set(gen)
    out = f"{ROOT}/results/phase2c"
    json.dump(gen, open(f"{out}/pilot_generate.json", "w"), indent=0)
    json.dump(judge, open(f"{out}/pilot_judge.json", "w"), indent=0)
    s = {"seed": SEED, "fold0": summary(list(info), info), "generate": summary(gen, info), "judge": summary(judge, info)}
    json.dump(s, open(f"{out}/pilot_sample_summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
