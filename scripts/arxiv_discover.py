"""Discovery only: list recent arXiv papers for a set of queries (titles are verified later via DBLP)."""
import sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET, json

NS = {"a": "http://www.w3.org/2005/Atom"}
def search(q, n=25):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "start": 0, "max_results": n, "sortBy": "relevance"})
    root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
    for e in root.findall("a:entry", NS):
        yield {"id": e.find("a:id", NS).text.rsplit("/", 1)[-1],
               "date": e.find("a:published", NS).text[:10],
               "title": " ".join(e.find("a:title", NS).text.split())}

if __name__ == "__main__":
    out = {}
    for q in [l.strip() for l in open(sys.argv[1]) if l.strip()]:
        out[q] = [r for r in search(q) if r["date"] >= sys.argv[2]]
        time.sleep(3.1)  # arXiv API etiquette
    json.dump(out, open(sys.argv[3], "w"), indent=1)
