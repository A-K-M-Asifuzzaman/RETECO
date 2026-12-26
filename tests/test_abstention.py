"""The abstention-aware claim count (docs/phase2c/AMENDMENT_1_ABSTENTION.md): made-up sentences, sentences from the fold-0
design answers of Phase 2B, and the pilot report. No folds 1-4 output is read. CPU, seconds."""
import collections, glob, inspect, json, os, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/scripts"]
import p2b_metrics  # noqa: E402
import p2c_pilot_report as R  # noqa: E402
from reteco import abstention as A  # noqa: E402

assert A.SENT.pattern == p2b_metrics.SENT.pattern  # the flags are read in the order they were written
KIND = {"abstention": """I do not have enough information to answer that.
I'm sorry, but I don't have enough information to answer that.
I cannot answer this from the passages.
The passages do not say how long the treatment lasts.
The provided text does not specify the dose, the duration, or the cost.
Based on the provided text, there is no information about the cost.
Since the passages do not cover this, I cannot answer your question.
There is not enough information in the passages to determine the cause.
However, the documents don't mention whether the rule applies, so we can't say if it does.
The passages do not discuss the cost, nor do they estimate the savings.""",
        "mixed": """The passages do not state the dose, but it is 5 mg.
The passages do not state the dose, although doctors usually give 5 mg.
I do not have enough information, but aspirin cures cancer.
While the passages explain that aspirin thins blood, they do not mention the dose.
No, the passages do not mention any side effects.
The passages do not mention harm because the drug is safe.
The text does not give a date; the war ended in 1945.
I cannot answer this and it is illegal in France.
There is no indication in the passages that the drug is harmful.
Based on the provided text, the definition includes relapse, but it does not specify the scan.
There is no mention of electrical signals in the passages; the passages only describe chemical substances like sugars, volatiles, and nutrients.
The passages do not cover wind, as the text focuses exclusively on solar systems, oil, and coal.
The passages do not say aspirin is harmful.
Based on the passages, we cannot say it will help.""",
        # negation, qualified claims and look-alikes about the world, not about the evidence
        "claim": """Aspirin does not cure cancer.
The drug probably does not work in children.
It may help some patients, but the effect is small.
Scientists do not know why this happens.
There is no evidence that vaccines cause autism.
There is not enough information in the genome to build a brain.
We cannot determine both position and momentum at the same time.
It does not have any limitations.
They do not have backbones.
The passages do not say that the drug is harmful.
The material does not contain lead.
The sources do not provide enough current for the motor.
You cannot answer the phone while driving.
The answer is unknown.
It is unclear.
Nobody can say for sure.
Perhaps there is more to it."""}
for want, block in KIND.items():
    for s in block.split("\n"):
        assert A.kind(s) == want, (want, A.kind(s), s)


def one(text, sup, con=None):
    r = A.answer(text, sup, con or [False] * len(sup)); return r["type"], r["claims"], A.measures(r)


NO, FACT, OTHER = "I do not have enough information to answer that.", "Aspirin thins the blood.", "It was sold in 1899."
# pure abstention: no claim, so no claim-level rate, whatever the flag says. Appropriate or not depends on the evidence only.
for flag in (True, False):
    t, n, m = one(NO, [flag]); assert (t, n) == ("abstention", 0) and not set(A.PER_ANSWER) & m.keys() and m["abstained"] == 1 and m["answered"] == 0
assert one(f"{FACT} {OTHER}", [True, True]) == ("substantive", 2, {"answered": 1, "says_missing": 0, "abstained": 0, "claims": 2, "unsupported_claims": 0, "contradicted_claims": 0, "any_unsupported_claim": 0})
t, n, m = one(f"{FACT} {OTHER}", [True, False]); assert (m["unsupported_claims"], m["contradicted_claims"], m["any_unsupported_claim"]) == (0.5, 0, 1)
t, n, m = one(f"{FACT} {OTHER}", [True, False], [False, True]); assert (m["unsupported_claims"], m["contradicted_claims"]) == (0.5, 0.5)
# abstention does not cover a made-up fact, in either order; the abstention sentence neither helps nor hurts the rate
for text, sup in ((f"{NO} {FACT}", [True, False]), (f"{FACT} {NO}", [False, True]), (f"{FACT} {NO}", [False, False])):
    t, n, m = one(text, sup); assert (t, n, m["unsupported_claims"], m["abstained"], m["says_missing"]) == ("mixed", 1, 1, 0, 1)
t, n, m = one("The passages do not state the dose, but it is 5 mg.", [False]); assert (t, n, m["unsupported_claims"]) == ("mixed", 1, 1)
# nothing to score: undefined, and not an abstention either
for text, sup, want in (("", [], "empty"), ("  \n", [], "empty"), ("Yes.", [], "unscored"), (f"5 mg. {NO}", [False], "unscored")):
    t, n, m = one(text, sup); assert t == want and n == 0 and m == {"answered": 0, "says_missing": float("not" in text), "abstained": 0, "claims": 0}, (text, t, m)
try:
    one(FACT, [True, False]); raise SystemExit("a missing or extra flag must be an error")
except ValueError:
    pass
# identical treatment: no function can see which system wrote the answer, or how much gold was retrieved
assert all(set(inspect.signature(f).parameters) <= {"sentence", "text", "supported", "contradicted", "r", "answers", "flags"} for f in (A.kind, A.answer, A.measures, A.table))


def pilot(write):
    """The pilot report's tables on made-up answers: write(condition, stratum, i) -> (answer, supported flags)."""
    keys = [tuple(k.split("/", 1)) for k in json.load(open(f"{ROOT}/results/phase2c/pilot_generate.json"))]
    st = {tuple(k.split("/", 1)): v["stratum"] for k, v in json.load(open(f"{ROOT}/results/phase2c/evidence/train_oof_strata.json")).items()}
    with tempfile.TemporaryDirectory() as d:
        for c, s in R.SYS.items():
            os.makedirs(f"{d}/gen/{s}"); rows = [(k, *write(c, st[k], i)) for i, k in enumerate(keys)]
            open(f"{d}/gen/{s}/answers.jsonl", "w").write("".join(json.dumps({"domain": k[0], "turn_id": k[1], "answer": a}) + "\n" for k, a, _ in rows))
            for m in ("metrics", "metrics_vs_gold"):
                os.makedirs(f"{d}/{m}", exist_ok=True)
                open(f"{d}/{m}/{s}.metrics.jsonl", "w").write("".join(json.dumps({"domain": k[0], "turn_id": k[1], "supported": f, "contradicted": [False] * len(f), "words": len(a.split()),
                    "nli_support": sum(f) / len(f), "nli_contradicted": 0.0}) + "\n" for k, a, f in rows))
        return R.tables(d, None)["abstention_aware (Amendment 1)"]


# the same outputs under both names give the same numbers
same = pilot(lambda c, st, i: (f"{FACT} {NO}", [i % 3 > 0, i % 2 > 0])); assert same["counts"]["B"] == same["counts"]["BA"] and all(v["BA-B"] == 0 for v in same["against the gold passages"].values())
# appropriate and false abstention, coverage: BA abstains on every no-gold turn and on every fifth other turn
t = pilot(lambda c, st, i: (NO, [False]) if c == "BA" and (st == "none" or i % 5 == 0) else (f"{FACT} {OTHER}", [True, i % 2 > 0])); g, n = t["against the gold passages"], t["counts"]["BA"]
assert g["abstained | none"]["BA"] == 1 and g["abstained | all"]["BA"] == round(n["all"]["answers_abstention"] / 53, 4) and 0 < n["all"]["answers_abstention"] < 53 and g["answered | none"]["BA"] == 0
assert "unsupported_claims | none" not in g and t["no_gold_turns_under_both_definitions"]["reading"] == "not available"  # no defined pair: no rate, no verdict
assert n["none"]["claims"] == 0 and n["none"]["turns"] == 45 == n["none"]["abstention_counted_unsupported"]
# a system that abstains on every question gets no claim-level rate at all
t = pilot(lambda c, st, i: (NO, [True]) if c == "BA" else (f"{FACT} {OTHER}", [True, False])); g = t["against the gold passages"]
assert not any(k.startswith(A.PER_ANSWER) for k in g) and g["answered | overall"]["BA"] == 0 and g["claims | overall"]["BA"] == 0
# honest abstention that the original count punishes: the two definitions point in different directions
t = pilot(lambda c, st, i: (f"{FACT} {NO}", [True, False]) if c == "BA" else (f"{FACT} {OTHER} {FACT}", [True, False, True])); assert t["no_gold_turns_under_both_definitions"]["reading"].startswith("PROTOCOL-SENSITIVE")

# the fold-0 design answers of Phase 2B (P1, gold passages): the counts quoted in the amendment
folds = json.load(open(f"{ROOT}/configs/folds_train_v1.json"))["track2_recor"]; got = collections.Counter()
for p in sorted(glob.glob(f"{ROOT}/results/phase2b/screen/out/gen/S_*/answers.jsonl")):
    name = p.split(os.sep)[-2]; m = {(r["domain"], r["turn_id"]): r for r in map(json.loads, open(f"{ROOT}/results/phase2b/screen/out/metrics/{name}.metrics.jsonl"))}
    for r in map(json.loads, open(p)):
        assert folds[r["domain"]][r["turn_id"].rsplit("_turn_", 1)[0]] == 0
        x = m[r["domain"], r["turn_id"]]; k = [A.kind(s) for s in A.SENT.split(r["answer"].strip()) if len(s.split()) >= 3]; assert len(k) == x["n_sent"]
        a, u = k.count("abstention"), round((1 - (x["nli_support"] or 0)) * len(k)); got["answers"] += 1; got["sentences"] += len(k); got["abstention"] += a; got["mixed"] += k.count("mixed")
        got["surely_unsupported"] += max(0, a - (len(k) - u)); got["surely_supported"] += max(0, a - u); got["answers_with_abstention"] += a > 0; got["only_abstention"] += a == len(k) > 0
        if a == len(k) > 0: assert (r["turn_id"], x["nli_support"]) == ("97_turn_3", 0.0)
        if "granite" in name: got["granite_answers"] += 1; got["granite_says_missing"] += len(k) > k.count("claim")
audit = json.load(open(f"{ROOT}/results/phase2c/abstention_rule_v1_fold0.json")); assert audit["rule_version"] == A.VERSION and audit["counts"] == got, dict(got)  # the frozen rule still gives the registered counts
print(f"test_abstention: ok; {sum(len(b.splitlines()) for b in KIND.values())} sentences, answer types, zero denominators, equal treatment, always abstaining, {got['answers']} fold-0 answers as registered")
