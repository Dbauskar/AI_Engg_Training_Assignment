"""Compare embedding models on the golden set, separately for short queries (error-code lookups, conflict) and ticket-length queries
(paraphrase, multi-source). Dense-only retrieval over the v2 chunks. Writes eval/results/embeddings.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sentence_transformers import SentenceTransformer
from eval.metrics import retrieval_scores
chunks = [c for c in map(json.loads, (ROOT / "indexes/v2/chunks.jsonl").read_text().splitlines()) if c["access_tier"] == "public"]
items = [json.loads(l) for l in (ROOT / "eval/golden_set.jsonl").read_text().splitlines() if l.strip()]
items = [i for i in items if not i["should_abstain"]]
MODELS = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ", "sentence-transformers/all-MiniLM-L6-v2": ""}
rows = []
for name, prefix in MODELS.items():
    m = SentenceTransformer(name)
    E = m.encode([c["embed_text"] for c in chunks], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    for group, cats in (("short (error_code, conflict)", ("error_code", "conflict")), ("ticket-length (paraphrase, multi_source)", ("paraphrase", "multi_source"))):
        sc = []
        for it in items:
            if it["category"] not in cats: continue
            q = m.encode([prefix + it["query"]], normalize_embeddings=True)[0]
            order = np.argsort(-(E @ q))[:5]
            sc.append(retrieval_scores([chunks[i] for i in order], it["expected_doc_ids"], 5))
        rows.append(dict(model=name.split("/")[1], query_group=group, n=len(sc), recall_at_5=np.mean([s["recall"] for s in sc]),
                         precision_at_5=np.mean([s["precision"] for s in sc]), mrr=np.mean([s["mrr"] for s in sc])))
df = pd.DataFrame(rows).round(3); print(df.to_string(index=False)); df.to_csv(ROOT / "eval/results/embeddings.csv", index=False)
