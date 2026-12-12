"""v2 retrieval: dense + BM25 -> RRF -> (optional cross-encoder) -> top-k, plus conflict detection and a similarity gate."""
from __future__ import annotations
import re, time
from dataclasses import dataclass, field
from .bm25 import bm25_search
from .conflict import ConflictInfo, detect
from .dense import BGE_QUERY_PREFIX, dense_search, embedder, load_index
from .fusion import rrf
from .rerank import rerank


@dataclass
class Retrieval:
    hits: list[dict]
    conflict: ConflictInfo
    gated: bool
    top_sim: float
    stages_ms: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _fill_dense_sims(query: str, hits: list[dict], index: str, model: str) -> None:
    """Hits that only came from BM25 have no dense similarity yet; compute it so confidence/gating are comparable."""
    missing = [h for h in hits if "score" not in h]
    if not missing:
        return
    import numpy as np
    _, col, _ = load_index(index)
    q = embedder(model).encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
    got = col.get(ids=[h["chunk_id"] for h in missing], include=["embeddings"])
    sims = {i: float(np.dot(q, e)) for i, e in zip(got["ids"], got["embeddings"])}
    for h in missing:
        h["score"] = round(sims[h["chunk_id"]], 4)


def _cap_per_doc(ranked: list[dict], k: int, max_per_doc: int | None) -> list[dict]:
    """Top-k with at most `max_per_doc` chunks per document, so five chunks of one manual do not crowd out the other relevant documents.
    Skipped chunks are used only if fewer than k remain."""
    if not max_per_doc: return ranked[:k]
    out, count, rest = [], {}, []
    for h in ranked:
        if count.get(h["doc_id"], 0) < max_per_doc: out.append(h); count[h["doc_id"]] = count.get(h["doc_id"], 0) + 1
        else: rest.append(h)
        if len(out) == k: break
    return out + rest[: k - len(out)]


def hybrid_search(query: str, cfg, role: str, index: str) -> Retrieval:
    r, model = cfg.retrieval, cfg.embedding["model"]
    n, rrf_k, final_k = r.get("top_k_per_retriever", 20), r.get("rrf_k", 60), r.get("final_k", 5)
    stages, notes = {}, []
    t = time.perf_counter(); dense = dense_search(query, index, role, model, n); stages["retrieve_dense"] = (time.perf_counter() - t) * 1000
    # BM25 only helps for exact identifiers; on long natural-language queries it adds noise that RRF then promotes
    # (measured: paraphrase hit@5 0.87 -> 0.52). So it runs only when the query contains an error code.
    use_bm25 = r.get("bm25_mode", "always") == "always" or bool(re.search(r.get("code_pattern", r"\bE-\d{4}\b"), query, re.I))
    t = time.perf_counter(); kw = bm25_search(query, index, role, n) if use_bm25 else []; stages["retrieve_bm25"] = (time.perf_counter() - t) * 1000
    if not use_bm25: notes.append("bm25_skipped_no_code")
    t = time.perf_counter()
    fused = rrf([[h["chunk_id"] for h in dense], [h["chunk_id"] for h in kw]], rrf_k)
    by_id = {h["chunk_id"]: dict(h) for h in kw}
    by_id.update({h["chunk_id"]: dict(by_id.get(h["chunk_id"], {}), **h) for h in dense})
    ranked = [dict(by_id[i], rrf=round(s, 5)) for i, s in sorted(fused.items(), key=lambda kv: -kv[1])]
    stages["fuse"] = (time.perf_counter() - t) * 1000
    rr = r.get("rerank", {})
    if rr.get("enabled"):
        t = time.perf_counter()
        try:
            import os
            if os.environ.get("SIMULATE_RERANK_FAILURE"): raise RuntimeError("simulated re-ranker failure")
            ranked = rerank(query, ranked[:n], rr["model"], rr.get("threshold"), final_k)
        except Exception:
            from ..obs.tracer import log_event
            log_event("fallback_rerank"); notes.append("fallback_rerank"); ranked = ranked[:3]       # RRF order, top-k 3
        stages["rerank"] = (time.perf_counter() - t) * 1000
    else:
        ranked = _cap_per_doc(ranked, final_k, r.get("max_per_doc"))
    _fill_dense_sims(query, ranked, index, model)
    t = time.perf_counter(); info = detect(ranked); stages["conflict_check"] = (time.perf_counter() - t) * 1000
    top_sim = max((h["score"] for h in ranked), default=0.0)
    # similarity gate; an exact keyword hit on a code is evidence on its own, so a strong BM25 match also opens the gate
    exact = any(h.get("bm25", 0) >= r.get("min_bm25_exact", 8.0) for h in ranked)
    gated = not ranked or (top_sim < r.get("min_similarity", 0.0) and not exact)
    if exact and top_sim < r.get("min_similarity", 0.0): notes.append("gate_opened_by_exact_keyword")
    return Retrieval(ranked, info, gated, top_sim, stages, notes)
