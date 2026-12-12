"""Cross-encoder re-ranker (local). Conditional in v2: enabled only if evaluation shows it earns its latency."""
from __future__ import annotations
from functools import lru_cache


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name)


def rerank(query: str, hits: list[dict], model: str, threshold: float | None = None, top_n: int = 5) -> list[dict]:
    """Raises on failure so the caller's fallback (RRF order, top-3) can run. Hits below `threshold` are dropped."""
    scores = _model(model).predict([(query, h["embed_text"]) for h in hits])
    out = sorted((dict(h, rerank=float(s)) for h, s in zip(hits, scores)), key=lambda h: -h["rerank"])
    if threshold is not None:
        out = [h for h in out if h["rerank"] >= threshold]
    return out[:top_n]
