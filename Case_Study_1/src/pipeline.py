"""End-to-end pipeline for one version: retrieve -> gate -> generate -> verify -> guard.
v1 = dense only. v2 = hybrid (BM25 + dense via RRF), optional re-rank, conflict detection.
The router and fallback chain plug in later around `make_draft`."""
from __future__ import annotations
import re, time
from dataclasses import dataclass, field
from .config import load_models, load_pipeline
from .generate.draft import Draft, make_draft
from .generate.prompts import INSUFFICIENT
from .ingest.pipeline import token_counter
from .retrieve.conflict import ConflictInfo
from .retrieve.confidence import confidence, margin_over_next_doc
from .retrieve.dense import dense_search, load_index
from .resilience.breaker import BreakerRegistry
from .resilience.fallback import AllModelsFailed, FallbackState, extractive_llm, resilient_llm, retrieve_with_fallback
from .retrieve.hybrid import Retrieval, hybrid_search
from .routing.router import SessionLedger, cost_if_strong, decide, extract_features, load_policy, needs_cascade

LEDGER = SessionLedger()                 # session spend (cost cap)
BREAKERS = BreakerRegistry()             # per-model circuit breakers (the fallback chain drives them; the router only reads them)


@dataclass
class Result:
    version: str
    role: str
    text: str
    verdict: str                      # pass | fail | abstain | gated
    retrieved: list[dict]             # chunk_id, doc_id, score, ...
    draft: Draft | None
    latency_s: float
    cost_usd: float = 0.0
    model: str = ""
    notes: list[str] = field(default_factory=list)
    confidence: str = "Low"
    confidence_score: float = 0.0
    conflict: dict = field(default_factory=dict)
    stages_ms: dict = field(default_factory=dict)
    trace_id: str = ""
    route: dict = field(default_factory=dict)
    fallback_events: list[str] = field(default_factory=list)


def _retrieve(query: str, cfg, role: str, index: str) -> Retrieval:
    r = cfg.retrieval
    if r["mode"] == "dense":
        hits = dense_search(query, index, role, cfg.embedding["model"], r["top_k"])
        top = hits[0]["score"] if hits else 0.0
        return Retrieval(hits, ConflictInfo(), not hits or top < r.get("min_similarity", 0.0), top)
    if r["mode"] == "hybrid":
        return hybrid_search(query, cfg, role, index)
    raise ValueError(f"unknown retrieval mode {r['mode']!r}")


def _brief(h: dict) -> dict:
    return {k: h[k] for k in ("chunk_id", "doc_id", "score", "access_tier", "bm25", "rrf", "rerank", "injection_flag") if k in h}


def run(query: str, role: str = "L1", version: str = "v1", model: str | None = None, llm=None, trace: bool = True,
        session_id: str = "", policy: str = "routed", force_tier: str | None = None, breakers: BreakerRegistry | None = None,
        ledger: SessionLedger | None = None) -> Result:
    """`trace=False` skips writing logs/traces.jsonl (offline evaluation runs).
    `policy`: routed | always_cheap | always_strong (router evaluation); `model` forces one specific model; `force_tier` is the Ops toggle."""
    res = _run(query, role, version, model, llm, session_id, policy, force_tier, breakers or BREAKERS, ledger or LEDGER)
    if trace:
        from .obs.tracer import build_trace, write_trace
        from .versioning.bundle import bundle_hash
        try: bh = bundle_hash(version)
        except Exception: bh = ""
        res.trace_id = write_trace(build_trace(res, query, bh, dict(session_id=session_id, route=res.route, circuit_state=(breakers or BREAKERS).states(), fallback_events=res.fallback_events)))["trace_id"]
    return res


def _run(query: str, role: str, version: str, model: str | None, llm, session_id: str, policy: str, force_tier: str | None,
         breakers: BreakerRegistry, ledger: SessionLedger) -> Result:
    t0 = time.perf_counter()
    cfg = load_pipeline(version)
    index = cfg.index or cfg.version
    chunks, _, _ = load_index(index)
    fb = FallbackState()
    ret = retrieve_with_fallback(lambda q, c, r, i: _retrieve(q, c, r, i), query, cfg, role, index, fb)
    brief = [_brief(h) for h in ret.hits]
    margin = margin_over_next_doc(ret.hits)
    band, score = confidence(ret.top_sim, margin, None, ret.conflict.conflict)
    base = dict(version=version, role=role, retrieved=brief, conflict=ret.conflict.as_dict(), stages_ms=ret.stages_ms,
                confidence=band, confidence_score=score)
    if ret.gated:
        return Result(text=INSUFFICIENT, verdict="gated", draft=None, latency_s=time.perf_counter() - t0, notes=["below_cutoff"] + ret.notes, fallback_events=fb.events, **base)
    canaries = {m for c in chunks.values() for m in re.findall(r"CANARY-\w+", c["text"])}
    internal = [c["text"] for c in chunks.values() if c["access_tier"] == "internal"]
    count = token_counter(cfg.embedding["model"])
    pol = load_policy()
    models = load_models()
    # ---- route
    feats = extract_features(query, ret.hits, band, score, ret.conflict.conflict, ledger.get(session_id or "none"), pol)
    if model: decision = decide(feats, pol, force_tier=None); decision.model, decision.reason, decision.cascade_allowed = model, "forced_model", False
    elif policy == "always_cheap": decision = decide(feats, pol, force_tier="cheap"); decision.reason, decision.cascade_allowed = "policy_always_cheap", False
    elif policy == "always_strong": decision = decide(feats, pol, force_tier="strong"); decision.reason, decision.cascade_allowed = "policy_always_strong", False
    else: decision = decide(feats, pol, breakers.is_open, force_tier)
    t_route = time.perf_counter()
    attempts = []
    def attempt(m: str):
        try:
            call = resilient_llm(llm, m, breakers, fb)
            d = make_draft(query, ret.hits, role, m, count, canaries, internal, use_clean_text=cfg.strip_injection, llm=call)
        except AllModelsFailed:
            fb.add("fallback_extractive", primary=m)
            d = make_draft(query, ret.hits, role, m, count, canaries, internal, use_clean_text=cfg.strip_injection, llm=extractive_llm(ret.hits))
            d.notes.append("extractive_fallback")
        attempts.append(dict(model=fb.used_model or m, verdict=d.verdict, pass_rate=d.verify.pass_rate, cost_usd=d.llm.cost_usd, notes=d.notes))
        return d
    d = attempt(decision.model)
    cascaded = False
    if needs_cascade(decision, d.verdict, d.verify.pass_rate, d.verify.forged_ids, d.guard.blocked, pol):
        d, cascaded = attempt(models.strong), True
        decision.tier, decision.model, decision.reason = "strong", models.strong, "cascade_verifier_fail"
    total_cost = sum(a["cost_usd"] for a in attempts)
    ledger.add(session_id or "none", total_cost)
    band, score = confidence(ret.top_sim, margin, d.verify.pass_rate if d.verdict != "abstain" else 1.0, ret.conflict.conflict)
    base.update(confidence=band, confidence_score=score)
    route = decision.as_dict() | dict(cascade=cascaded, attempts=attempts, cost_if_strong=cost_if_strong(d.llm.prompt_tokens, d.llm.completion_tokens))
    route["tier"] = decision.tier
    return Result(text=d.text, verdict=d.verdict, draft=d, latency_s=time.perf_counter() - t0, cost_usd=total_cost, model=decision.model,
                  notes=d.notes + ret.notes + (["cascaded"] if cascaded else []), route=route, fallback_events=fb.events, **base)
