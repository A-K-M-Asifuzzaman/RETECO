"""Fetch arXiv metadata (title, authors, date, abstract, comments/journal-ref) for given ids."""
import sys, json, urllib.request, urllib.parse, xml.etree.ElementTree as ET
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
ids = sys.argv[1].split(",")
url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
for e in root.findall("a:entry", NS):
    g = lambda p: (e.find(p, NS).text if e.find(p, NS) is not None else "")
    print(json.dumps({"id": g("a:id").rsplit("/", 1)[-1], "date": g("a:published")[:10],
      "title": " ".join(g("a:title").split()), "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
      "comment": g("x:comment"), "jref": g("x:journal_ref"), "abstract": " ".join(g("a:summary").split())}))
