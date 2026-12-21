"""Dataset integrity audit (train/dev only): ids, splits, qrels, duplicates, shared gold, doc-id label leakage.
Document-id patterns are inspected HERE ONLY, to quantify the leak; no retrieval code may use them."""
import collections, hashlib, json, os, re, sys
root = sys.argv[1]; norm = lambda s: re.sub(r"\W+", " ", re.sub(r"<[^>]+>", " ", s)).lower().strip()
folds = json.load(open("configs/folds_train_v1.json")); manifest = json.load(open(f"{root}/split_manifest.json"))
out = {}
for tr in ("track1_tempo", "track2_recor"):
    c = collections.Counter(); seen_q, seen_doc = {}, {}
    for dom in sorted(os.listdir(f"{root}/{tr}")):
        d = f"{root}/{tr}/{dom}"; ids, dup = set(), set()
        for l in open(f"{d}/documents.jsonl"):
            r = json.loads(l); i = r["id" if tr == "track1_tempo" else "doc_id"]
            c["doc_id_duplicates"] += i in ids; ids.add(i); c["docs"] += 1; c["empty_docs"] += not r["content"].strip()
            h = hashlib.blake2b("".join(r["content"].split()).encode(), digest_size=12).digest()
            c["exact_duplicate_docs_within_domain"] += h in dup; dup.add(h)
            h2 = hashlib.blake2b(norm(r["content"]).encode(), digest_size=12).digest()
            if seen_doc.setdefault(h2, dom) != dom: c["same_text_in_another_domain"] += 1
        gold, groups = {}, {}
        for sp in ("train", "dev"):
            if tr == "track1_tempo":
                recs = [json.loads(l) for l in open(f"{d}/examples_{sp}.jsonl")]; steps = [json.loads(l) for l in open(f"{d}/steps_{sp}.jsonl")]
                top = {r["id"]: set(r["gold_ids"]) for r in recs}; qs = {r["id"]: r["query"] for r in recs}; groups[sp] = set(top)
                c["steps_with_parent_outside_split"] += sum(r["id"] not in top for r in steps)
                st = {s["step_id"]: set(s["gold_ids"]) for r in steps for s in r["steps"]}
                c["step_gold_not_in_query_gold"] += sum(not set(s["gold_ids"]) <= top.get(r["id"], set()) for r in steps for s in r["steps"])
                c["guidance_id_mismatch"] += len({json.loads(l)["id"] for l in open(f"{d}/guidance_{sp}.jsonl")} ^ set(top))
                files = [("qrels", top), ("qrels_steps", st)]
            else:
                recs = json.load(open(f"{d}/benchmark_{sp}.json")); groups[sp] = {r["id"] for r in recs}; qs = {r["id"]: r["turns"][0]["query"] for r in recs}
                top = {f"{r['id']}_turn_{t['turn_id']}": set(t["gold_doc_ids"]) for r in recs for t in r["turns"] if t["gold_doc_ids"]}
                for r in recs:
                    for i, t in enumerate(r["turns"]):
                        c["turns"] += 1; c["turns_with_privileged_reasoning_field"] += bool(t.get("subquestion_reasoning"))
                        c["history_field_not_equal_to_previous_turns"] += i > 0 and not all(p["query"] in t["conversation_history"] for p in r["turns"][:i])
                        c["current_answer_inside_history"] += bool(t["answer"]) and t["answer"] in t["conversation_history"]
                files = [("qrels", top)]
            for f, g in files:
                q = collections.defaultdict(set)
                for l in open(f"{d}/{f}_{sp}.txt"):
                    t, _, x, rel = l.split(); q[t] |= {x} if int(rel) > 0 else set()
                c[f"{f}_disagree_with_gold_ids"] += sum(q.get(t, set()) != g[t] for t in g) + len(set(q) - set(g))
                c["gold_missing_from_corpus"] += sum(len(v - ids) for v in g.values())
            gold[sp] = set().union(*top.values())
            for i, x in qs.items(): seen_q.setdefault(norm(x), []).append((sp, dom, i))
        c["group_ids_in_both_splits"] += len(groups["train"] & groups["dev"])
        c["fold_groups_not_matching_train"] += len(set(folds[tr][dom]) ^ groups["train"])
        c["dev_gold"] += len(gold["dev"]); c["dev_gold_also_train_gold"] += len(gold["dev"] & gold["train"])
        if tr == "track2_recor":
            pos = re.compile(r"_doc_\d+$"); m = [bool(pos.search(x)) for x in ids]
            if any(m):
                g = gold["train"] | gold["dev"]; p = {x for x in ids if pos.search(x)}
                c["leaky_domains"] += 1; c["leaky_ids_marked_positive"] += len(p); c["leaky_marked_and_gold"] += len(p & g); c["leaky_domain_gold"] += len(g)
    c["query_text_in_both_splits"] = sum({"train", "dev"} <= {s for s, *_ in v} for v in seen_q.values())
    c["query_text_repeated"] = sum(len(v) > 1 for v in seen_q.values())
    out[tr] = dict(c)
print(json.dumps({"tracks": out, "manifest_seed": manifest.get("seed")}, indent=1))
