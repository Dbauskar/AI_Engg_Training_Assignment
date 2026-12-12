import sys, time, json, numpy as np
sys.path.insert(0, "spike")
from corpus import build
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import re
docs, golden = build()
golden = [g for g in golden if g["cat"] in ("error_code", "paraphrase")]
texts = [d["text"] for d in docs]; ids = [d["id"] for d in docs]
tok = lambda s: re.findall(r"[a-z0-9\-]+", s.lower())
bm25 = BM25Okapi([tok(t) for t in texts])
def dense_index(name):
    m = SentenceTransformer(name)
    return m, m.encode(texts, normalize_embeddings=True)
def rrf(lists, k=60):
    s = {}
    for l in lists:
        for r, i in enumerate(l): s[i] = s.get(i, 0) + 1 / (k + r + 1)
    return sorted(s, key=s.get, reverse=True)
def mk_dense(m, E):
    return lambda q, n: list(np.argsort(-(E @ m.encode(q, normalize_embeddings=True)))[:n])
bm = lambda q, n: list(np.argsort(-bm25.get_scores(tok(q)))[:n])
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
def systems():
    out = {}
    for nm, label in [("sentence-transformers/all-MiniLM-L6-v2", "minilm"), ("BAAI/bge-small-en-v1.5", "bge")]:
        m, E = dense_index(nm); d = mk_dense(m, E)
        out[f"dense_{label} (A/v1-style)"] = lambda q, d=d: d(q, 5)
        out[f"hybrid_{label}"] = lambda q, d=d: rrf([d(q, 20), bm(q, 20)])[:5]
        def hr(q, d=d):
            c = rrf([d(q, 20), bm(q, 20)])[:20]
            sc = ce.predict([(q, texts[i]) for i in c])
            return [c[i] for i in np.argsort(-sc)[:5]]
        out[f"hybrid+rerank_{label} (C/v2)"] = hr
    out["bm25_only"] = lambda q: bm(q, 5)
    return out
rows = []
for name, fn in systems().items():
    for cat in ("error_code", "paraphrase"):
        G = [g for g in golden if g["cat"] == cat]; hit = mrr = prec = rec = 0; lat = []
        for g in G:
            t = time.perf_counter(); top = [ids[i] for i in fn(g["q"])]; lat.append((time.perf_counter() - t) * 1000)
            rel = set(g["rel"]); hits = [x in rel for x in top]
            hit += any(hits); prec += sum(hits) / 5; rec += sum(hits) / len(rel)
            mrr += next((1 / (r + 1) for r, h in enumerate(hits) if h), 0)
        n = len(G)
        rows.append(dict(system=name, cat=cat, hit5=round(hit / n, 3), recall5=round(rec / n, 3), prec5=round(prec / n, 3),
                         mrr=round(mrr / n, 3), p50_ms=round(np.percentile(lat, 50)), p95_ms=round(np.percentile(lat, 95))))
json.dump(rows, open("spike/retrieval_results.json", "w"), indent=1)
import pandas as pd; print(pd.DataFrame(rows).to_string(index=False))
