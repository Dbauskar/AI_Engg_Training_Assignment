"""Dense retrieval over indexes/<version>/ (ChromaDB, cosine). The access-tier filter is applied inside the query,
driven by the session role only, never by anything in the query text."""
from __future__ import annotations
import json
from functools import lru_cache
from ..config import ROOT

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ROLE_TIERS = {"L1": ["public"], "L2": ["public", "internal"]}


@lru_cache(maxsize=4)
def load_index(version: str):
    import chromadb
    d = ROOT / "indexes" / version
    if not (d / "manifest.json").exists():
        raise FileNotFoundError(f"index {version} not built: run python scripts/build_index.py --version {version}")
    chunks = {c["chunk_id"]: c for c in map(json.loads, (d / "chunks.jsonl").read_text().splitlines()) if c}
    col = chromadb.PersistentClient(path=str(d / "chroma")).get_collection("chunks")
    return chunks, col, json.loads((d / "manifest.json").read_text())


@lru_cache(maxsize=2)
def embedder(model: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model)


def tier_filter(role: str) -> dict:
    if role not in ROLE_TIERS:
        raise ValueError(f"unknown role {role!r}")
    return {"access_tier": {"$in": ROLE_TIERS[role]}}


def dense_search(query: str, version: str, role: str, model: str, k: int = 5) -> list[dict]:
    """Returns chunk dicts (best first) with `score` = cosine similarity."""
    chunks, col, _ = load_index(version)
    q = embedder(model).encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    r = col.query(query_embeddings=q, n_results=k, where=tier_filter(role))
    return [dict(chunks[i], score=round(1 - dist, 4)) for i, dist in zip(r["ids"][0], r["distances"][0])]
