"""Retrieval-only comparison (no LLM calls): v1 dense vs v2 hybrid vs v2 hybrid + re-rank.
Queries: error-code lookups (30) and ticket-body paraphrases without the code (60, own ticket excluded from results).
A hit = a retrieved chunk that contains the fact's error code. Replaced by the full golden set in eval/run_eval.py."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import load_pipeline
from src.retrieve.dense import dense_search
from src.retrieve.hybrid import hybrid_search

facts = json.load(open(ROOT / "data/raw/facts.json"))
tickets = [json.load(open(p)) for p in sorted((ROOT / "data/raw/tickets").glob("*.json"))]
Q = [("error_code", f"What does error {f['code']} mean on {f['product']}?", f["code"], None) for f in facts]
Q += [("paraphrase", f"{t['product']}: {t['body']}", t["error_code"], t["ticket_id"]) for t in tickets]

cfg1, cfg2 = load_pipeline("v1"), load_pipeline("v2")
cfg2r = cfg2.model_copy(deep=True); cfg2r.retrieval["rerank"]["enabled"] = True
SYSTEMS = {
    "v1 dense (500-tok fixed)": lambda q: dense_search(q, "v1", "L1", cfg1.embedding["model"], 8),
    "v2 dense only (structure chunks)": lambda q: dense_search(q, "v2", "L1", cfg2.embedding["model"], 8),
    "v2 hybrid (BM25+dense, RRF)": lambda q: hybrid_search(q, cfg2, "L1", "v2").hits,
    "v2 hybrid + re-rank": lambda q: hybrid_search(q, cfg2r, "L1", "v2").hits,
}
SYSTEMS["v2 dense only (structure chunks)"]("warm", ) ; [f("warm") for f in SYSTEMS.values()]
rows = []
for name, fn in SYSTEMS.items():
    for cat in ("error_code", "paraphrase"):
        hit = mrr = 0; lat = []; n = 0
        for c, q, code, own in Q:
            if c != cat: continue
            t = time.perf_counter(); hits = fn(q); lat.append((time.perf_counter() - t) * 1000)
            hits = [h for h in hits if h["doc_id"] != own][:5]
            rel = [code in h["text"] for h in hits]
            hit += any(rel); mrr += next((1 / (i + 1) for i, r in enumerate(rel) if r), 0); n += 1
        rows.append(dict(system=name, category=cat, n=n, hit_at_5=round(hit / n, 3), mrr=round(mrr / n, 3), p50_ms=round(np.percentile(lat, 50)), p95_ms=round(np.percentile(lat, 95))))
import pandas as pd
df = pd.DataFrame(rows); print(df.to_string(index=False))
(ROOT / "eval/results").mkdir(exist_ok=True); df.to_csv(ROOT / "eval/results/retrieval_probe.csv", index=False)
