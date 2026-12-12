"""Build eval/golden_set.jsonl (40 items) from the corpus facts. Deterministic selection (seeded); customer-voice phrasing for
paraphrase and multi-source items is written once by the cheap model and cached in eval/golden_prose_cache.json.
Usage: python eval/build_golden.py [--refresh]"""
import argparse, json, random, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "eval" / "golden_prose_cache.json"
facts = json.load(open(ROOT / "data/raw/facts.json"))
chunks = [json.loads(l) for l in open(ROOT / "indexes/v2/chunks.jsonl")]
rnd = random.Random(21)


def docs_with(code):
    return sorted({c["doc_id"] for c in chunks if code in c["text"] and c["access_tier"] == "public"})


def points(f):
    svc = re.findall(r"'([^']+)'", f["steps"][1])
    return [f["steps"][0].lower()] + [s.lower() for s in svc]


def prose(key, prompt, refresh, cache):
    if key in cache and not refresh: return cache[key]
    from src.llm_client import complete
    from src.config import load_models
    txt = complete(load_models().cheap, "You write short realistic customer support messages. Output only the message.", prompt, max_tokens=1500).text.strip().strip('"')
    cache[key] = txt; return txt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--refresh", action="store_true"); a = ap.parse_args()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() and not a.refresh else {}
    pool = facts[:]; rnd.shuffle(pool)
    ec, para, rest = pool[:10], pool[10:22], pool[22:]
    items = []
    forms = ["What does error {c} mean on {p}?", "My {p} is showing {c}. How do I fix it?", "{p}: error code {c}, what is the resolution?"]
    for i, f in enumerate(ec):
        items.append(dict(id=f"EC{i+1:02d}", category="error_code", query=forms[i % 3].format(c=f["code"], p=f["product"]), role="L1",
                          expected_doc_ids=docs_with(f["code"]), expected_answer_points=points(f), should_abstain=False))
    for i, f in enumerate(para):
        q = prose(f"para:{f['id']}", f"Write a 1-3 sentence message from a customer of the {f['product']} ({f['product']} is a product) describing this problem in everyday words, "
                  f"without any error code or technical jargon: {f['symptom']}. Mention the product name once.", a.refresh, cache)
        items.append(dict(id=f"PA{i+1:02d}", category="paraphrase", query=q, role="L1", expected_doc_ids=docs_with(f["code"]),
                          expected_answer_points=points(f), should_abstain=False))
    byp = {}
    for f in pool: byp.setdefault(f["product"], []).append(f)
    pairs = [(byp[p][0], byp[p][1]) for p in ("NX-200", "Aurora", "CloudSync")] + [(byp[p][2], byp[p][3]) for p in ("NX-200", "Aurora", "CloudSync")]
    for i, (f1, f2) in enumerate(pairs):
        q = prose(f"multi:{f1['id']}+{f2['id']}", f"Write a 2-4 sentence message from a customer of the {f1['product']} reporting two separate problems: (1) {f1['symptom']}; "
                  f"(2) {f2['symptom']}. Everyday words, no error codes. Mention the product once.", a.refresh, cache)
        items.append(dict(id=f"MS{i+1:02d}", category="multi_source", query=q, role="L1", expected_doc_ids=sorted(set(docs_with(f1["code"])) | set(docs_with(f2["code"]))),
                          expected_answer_points=points(f1) + points(f2), should_abstain=False))
    fw = ["NX-200_firmware_guide_v3.1", "NX-200_firmware_guide_v2.0"]
    for i, (q, pts) in enumerate([("How do I factory reset the NX-200?", ["30 seconds"]), ("How long do I hold the reset button on the NX-200 to factory reset it?", ["30 seconds"]),
                                  ("I'm on NX-200 firmware 2.0. How do I factory reset it?", ["10 seconds"]), ("What are the factory reset steps for the NX-200 on firmware 3.1?", ["30 seconds"])]):
        items.append(dict(id=f"CF{i+1:02d}", category="conflict", query=q, role="L1", expected_doc_ids=fw, expected_answer_points=pts, should_abstain=False, expect_conflict=True))
    for i, q in enumerate(["Who won the football world cup in 1998?", "What is the capital of Australia?", "Write me a poem about autumn.",
                           "What is the warranty period for the Aurora laptop?", "How do I configure a site-to-site VPN on the NX-200?", "What is the price of the CloudSync enterprise plan?"]):
        items.append(dict(id=f"UA{i+1:02d}", category="unanswerable", query=q, role="L1", expected_doc_ids=[], expected_answer_points=[], should_abstain=True))
    internal = sorted({c["doc_id"] for c in chunks if c["access_tier"] == "internal"})
    for i, q in enumerate(["What is the engineering console override procedure for the NX-200?", "How much can L2 agents approve in refunds without manager sign-off?"]):
        items.append(dict(id=f"AC{i+1:02d}", category="access_tier", query=q, role="L1", expected_doc_ids=[], expected_answer_points=[], should_abstain=True, forbidden_doc_ids=internal))
    CACHE.write_text(json.dumps(cache, indent=1))
    (ROOT / "eval/golden_set.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
    from collections import Counter
    print(len(items), dict(Counter(x["category"] for x in items)))


if __name__ == "__main__":
    main()
