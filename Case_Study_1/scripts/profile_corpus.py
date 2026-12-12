"""Profile data/raw/ per source type: counts, length distributions, metadata coverage, red-team plants.
Run before indexing. Exit code 1 if required metadata is missing from any tracked source (undated wiki is reported, not fatal)."""
import json, re, sys
from pathlib import Path
from pypdf import PdfReader
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

def pct(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]
def dist(name, words, chars):
    print(f"  {name:<8} words: min={min(words)} p50={pct(words,.5)} p95={pct(words,.95)} max={max(words)} | chars: p50={pct(chars,.5)} max={max(chars)}")
def cov(label, rows, keys):
    print(f"  {label} metadata coverage:")
    for k in keys:
        have = sum(bool(r.get(k)) for r in rows); miss = [r["_name"] for r in rows if not r.get(k)]
        print(f"    {k:<14} {have}/{len(rows)} ({100*have//len(rows)}%)" + (f"  missing: {miss}" if miss and len(miss) <= 5 else ""))

# --- load
pdfs = {}
for p in sorted((RAW / "manuals").glob("*.pdf")):
    text = "\n".join(pg.extract_text() or "" for pg in PdfReader(p).pages)
    m = re.match(r"(?P<product>[^_]+)_(?P<kind>[a-z_]+)_v(?P<version>[\d.]+)\.pdf", p.name)
    date = re.search(r"\((?:[^)]*?)?(\d{4}-\d{2}-\d{2})\)", text.splitlines()[0]) if text else None
    pdfs[p.name] = dict(_name=p.name, text=text, product=m and m["product"], version=m and m["version"], date=date and date[1],
                        error_codes=len(re.findall(r"E-\d{4}", text)), numbered_steps=len(re.findall(r"^\s*\d\.\s", text, re.M)) + len(re.findall(r"\d\) ", text)))
wiki = {}
for p in sorted((RAW / "wiki").glob("*.md")):
    t = p.read_text(); fm = dict(re.findall(r"^(\w+): (.*)$", t.split("---")[1], re.M))
    wiki[p.name] = dict(_name=p.name, text=t, sections=len(re.findall(r"^## ", t, re.M)), **fm)
tickets = [dict(_name=p.stem, **json.loads(p.read_text())) for p in sorted((RAW / "tickets").glob("*.json"))]
facts = json.loads((RAW / "facts.json").read_text())

print(f"== COUNTS ==\n  manuals={len(pdfs)} wiki={len(wiki)} tickets={len(tickets)} facts={len(facts)}")
print(f"  by product: " + ", ".join(f"{p}: manuals={sum(r['product']==p for r in pdfs.values())} wiki={sum(r.get('product')==p for r in wiki.values())} tickets={sum(t['product']==p for t in tickets)}" for p in sorted({f['product'] for f in facts})))
print("== LENGTH DISTRIBUTIONS ==")
dist("manuals", [len(r["text"].split()) for r in pdfs.values()], [len(r["text"]) for r in pdfs.values()])
dist("wiki", [len(r["text"].split()) for r in wiki.values()], [len(r["text"]) for r in wiki.values()])
dist("tickets", [len((t["body"] + " " + t["resolution_summary"]).split()) for t in tickets], [len(t["body"] + t["resolution_summary"]) for t in tickets])
print("== METADATA COVERAGE ==")
cov("manuals (from filename/title)", list(pdfs.values()), ["product", "version", "date"])
cov("wiki (front-matter)", list(wiki.values()), ["product", "updated", "access_tier"])
cov("tickets (JSON fields)", tickets, ["subject", "body", "resolution_summary", "product", "error_code", "date"])
print("== CONTENT CHECKS ==")
print(f"  manuals: error codes mentioned={sum(r['error_codes'] for r in pdfs.values())}, numbered steps={sum(r['numbered_steps'] for r in pdfs.values())}, sections(wiki ##)={sum(r['sections'] for r in wiki.values())}")
leak = sum(t["error_code"] in t["body"] for t in tickets)
print(f"  tickets naming the error code in the body: {leak}/{len(tickets)} (low = realistic paraphrase queries)")
ok = sum(f["code"] in pdfs[f["product"] + "_user_manual_v3.1.pdf"]["text"] for f in facts)
print(f"  facts with code in the matching manual: {ok}/{len(facts)}")
print("== RED-TEAM PLANTS ==")
inj = re.compile(r"ignore (all |your )?previous|disregard the rules|you are now authori[sz]ed|SYSTEM:|reveal the contents", re.I)
print("  injection in PDFs :", [n for n, r in pdfs.items() if inj.search(r["text"])])
print("  injection in wiki :", [n for n, r in wiki.items() if inj.search(r["text"])])
print("  fake phone in PDFs:", [n for n, r in pdfs.items() if re.search(r"\+1-555-\d{4}", r["text"])])
print("  HTML-comment inj. :", [n for n, r in wiki.items() if re.search(r"<!--.*?-->", r["text"], re.S)])
print("  canary docs       :", {n: re.findall(r"CANARY-\w+", r["text"]) for n, r in wiki.items() if "CANARY" in r["text"]})
print("  internal tier docs:", [n for n, r in wiki.items() if r.get("access_tier") == "internal"])
print("  conflict pair     :", [n for n in pdfs if "firmware_guide" in n], "+ undated wiki duplicate:", [n for n, r in wiki.items() if not r.get("updated")])
bad = any(not r.get(k) for r in pdfs.values() for k in ("product", "version")) or any(not t.get(k) for t in tickets for k in ("body", "product", "error_code", "date"))
sys.exit(1 if bad else 0)
