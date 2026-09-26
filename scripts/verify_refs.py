"""Verify candidate references against Crossref (fallback: arXiv) and emit BibTeX only for verified matches.
(As of 2026-09-26 DBLP's API sits behind a bot challenge and OpenAlex's keyless budget was exhausted, so Crossref is primary.)

Input : TSV of <area>\t<title>
Output: references/papers.bib (verified only), references/verification.tsv (every candidate + status)
A candidate is VERIFIED when a DBLP/arXiv record's normalized title matches with ratio >= 0.93.
Published (non-arXiv DOI) records are preferred over preprint records.
"""
import json, re, sys, time, difflib, urllib.parse, urllib.request, xml.etree.ElementTree as ET

def norm(t): return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", t.lower())).strip()
def sim(a, b): return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "reteco-research/0.1 (reference verification)"})
            return urllib.request.urlopen(req, timeout=60).read().decode()
        except Exception as e:
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)

def crossref(title):
    q = urllib.parse.quote_plus(re.sub(r"[^\w\s-]", " ", title)[:200])
    items = json.loads(get(f"https://api.crossref.org/works?query.bibliographic={q}&rows=10"
                           "&select=title,DOI,type,container-title,issued,author"))["message"]["items"]
    good = [w for w in items if w.get("title") and sim(title, w["title"][0]) >= 0.93 and w.get("type") != "posted-content"]
    return good[0] if good else None

def cr_bib(w, area):
    auth = [" ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name", "") for a in w.get("author", [])]
    year = w["issued"]["date-parts"][0][0]
    src = (w.get("container-title") or [""])[0]
    first = re.sub(r"\W", "", (w.get("author") or [{}])[0].get("family", "anon")).lower()
    key = f"{first}{year}{re.sub(r'[^a-z0-9]', '', norm(w['title'][0]).split()[0])}"
    typ = "article" if w["type"] == "journal-article" else "inproceedings"
    field = "journal" if typ == "article" else "booktitle"
    lines = [f"@{typ}{{{key},", f"  title = {{{w['title'][0]}}},", f"  author = {{{' and '.join(auth)}}},",
             f"  year = {{{year}}},", f"  {field} = {{{src}}},", f"  doi = {{{w['DOI']}}},"]
    return key, src, year, w["DOI"], f"% area={area}\n" + "\n".join(lines) + "\n}"

NS = {"a": "http://www.w3.org/2005/Atom"}
def arxiv(title):
    q = urllib.parse.urlencode({"search_query": 'ti:"%s"' % re.sub(r'["\\]', " ", title)[:200], "max_results": 5})
    root = ET.fromstring(get("http://export.arxiv.org/api/query?" + q))
    for e in root.findall("a:entry", NS):
        t = " ".join(e.find("a:title", NS).text.split())
        if sim(title, t) >= 0.93:
            return {"id": e.find("a:id", NS).text.rsplit("/", 1)[-1].split("v")[0], "title": t,
                    "year": e.find("a:published", NS).text[:4],
                    "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)]}
    return None

import os
CACHE = "references/verify_cache.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
bib, rows = [], []
for ln in open(sys.argv[1]):
    if not ln.strip(): continue
    area, title = ln.rstrip("\n").split("\t", 1)
    if title in cache:
        r = cache[title]; rows.append(r["row"]); bib += [r["bib"]] if r["bib"] else []; continue
    try:
        w = crossref(title); time.sleep(0.5)
    except RuntimeError:
        rows.append([area, title, "ERROR-RETRY", "", "", "", ""]); print(rows[-1][:3], flush=True); continue
    if w:
        key, src, year, doi, b = cr_bib(w, area)
        bib.append(b)
        rows.append([area, title, "VERIFIED-CROSSREF", src, year, doi, key])
        print(rows[-1][:4], flush=True)
        cache[title] = {"row": rows[-1], "bib": b}; json.dump(cache, open(CACHE, "w"))
        continue
    try:
        ax = arxiv(title); time.sleep(3.1)
    except RuntimeError:
        rows.append([area, title, "ERROR-RETRY", "", "", "", ""]); continue
    if ax:
        key = re.sub(r"\W", "", ax["authors"][0].split()[-1]).lower() + ax["year"] + re.sub(r"\W", "", norm(ax["title"]).split()[0])
        auth = " and ".join(ax["authors"])
        bib.append(f"% area={area}\n@misc{{{key},\n  title = {{{ax['title']}}},\n  author = {{{auth}}},\n  year = {{{ax['year']}}},\n"
                   f"  eprint = {{{ax['id']}}},\n  archivePrefix = {{arXiv}},\n  url = {{https://arxiv.org/abs/{ax['id']}}}\n}}")
        rows.append([area, title, "VERIFIED-ARXIV", "arXiv", ax["year"], "arXiv:" + ax["id"], key])
    else:
        rows.append([area, title, "UNVERIFIED", "", "", "", ""])
    cache[title] = {"row": rows[-1], "bib": bib[-1] if rows[-1][2] == "VERIFIED-ARXIV" else ""}; json.dump(cache, open(CACHE, "w"))
    print(rows[-1][:3], flush=True)

open("references/papers.bib", "w").write("\n\n".join(bib) + "\n")
with open("references/verification.tsv", "w") as f:
    f.write("area\tcandidate_title\tstatus\tvenue\tyear\tdoi_or_url\tkey\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
print(sum(r[2].startswith("VERIFIED") for r in rows), "verified of", len(rows), "| retry:", sum(r[2] == "ERROR-RETRY" for r in rows))
