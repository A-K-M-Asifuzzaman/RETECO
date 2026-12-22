"""Blinded pairwise human-review kit for two systems (pre-registration section 4).
Draws N turns from the given answer files with a fixed seed, stratified round-robin over domains. A/B order is
randomized per item. Writes review.csv (what the reviewer sees), key.json (which system is A; keep it away from the
reviewer) and RUBRIC.md. No score is produced here; results exist only if a human fills in review.csv.
usage: p2b_human_kit.py --data DIR --x name=answers.jsonl --y name=answers.jsonl --out DIR [--n 60] [--seed 2027]"""
import argparse, csv, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{HERE}/../src")
from reteco.gen import load_turns, read_answers  # noqa: E402
from reteco.judge import DIMENSIONS  # noqa: E402

RUBRIC = """# Human review rubric (blinded)

For each row, read the conversation, the passages and the current question. Then rate response A and response B
separately on each dimension from 1 (worst) to 5 (best), and give an overall preference (A, B or tie).
Do not try to guess which system produced which response.

| Dimension | Question |
|---|---|
""" + "\n".join(f"| {d} | {q} {how} |" for d, (q, how, _) in DIMENSIONS.items()) + """

Scale anchors used by the automatic proxy judge, for reference:

""" + "\n".join(f"- **{d}:** " + "; ".join(f"{k} = {v}" for k, v in sorted(a.items(), reverse=True)) for d, (_, _, a) in DIMENSIONS.items()) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--x", required=True); ap.add_argument("--y", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    (nx, px), (ny, py) = a.x.split("=", 1), a.y.split("=", 1)
    ax, ay = read_answers(px), read_answers(py)
    keys = sorted(ax.keys() & ay.keys()); rng = random.Random(a.seed)
    by = {}
    for k in keys:
        by.setdefault(k[0], []).append(k)
    for v in by.values():
        rng.shuffle(v)
    pick, doms = [], sorted(by)
    while len(pick) < min(a.n, len(keys)):
        for d in doms:
            if by[d] and len(pick) < a.n:
                pick.append(by[d].pop())
    turns = {(t.domain, t.tid): t for d in sorted({k[0] for k in pick}) for t in load_turns(a.data, d, "train")}
    os.makedirs(a.out, exist_ok=True); key = {}
    with open(f"{a.out}/review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "conversation_so_far", "passages", "current_question", "response_A", "response_B"] +
                   [f"{s}_{d}" for s in "AB" for d in DIMENSIONS] + ["preference", "notes"])
        for i, k in enumerate(pick, 1):
            t = turns[k]; flip = rng.random() < 0.5
            A, B = (ay[k], ax[k]) if flip else (ax[k], ay[k])
            key[i] = {"turn_id": k[1], "domain": k[0], "A": ny if flip else nx, "B": nx if flip else ny}
            w.writerow([i, t.history or "(first question)", "\n\n".join(f"[{j}] {p}" for j, p in enumerate(t.passages, 1)), t.query, A, B] +
                       [""] * (2 * len(DIMENSIONS)) + ["", ""])
    json.dump(key, open(f"{a.out}/key.json", "w"), indent=1)
    open(f"{a.out}/RUBRIC.md", "w").write(RUBRIC)
    print("wrote", len(pick), "items to", a.out)


if __name__ == "__main__":
    main()
