"""Trace record schema (validated on every write, and by the observability tests)."""
from __future__ import annotations
from pydantic import BaseModel, Field


class Span(BaseModel):
    name: str
    start_ms: float
    duration_ms: float
    attrs: dict = Field(default_factory=dict)


class ChunkRef(BaseModel):
    chunk_id: str
    doc_id: str
    access_tier: str = "public"
    score: float | None = None
    bm25: float | None = None
    rrf: float | None = None
    rerank: float | None = None
    injection_flag: bool = False


class TraceRecord(BaseModel):
    trace_id: str
    ts: str
    version: str
    bundle_hash: str = ""
    role: str
    session_id: str = ""
    query: str
    chunks: list[ChunkRef] = Field(default_factory=list)
    confidence: str = "Low"
    confidence_score: float = 0.0
    conflict: bool = False
    injection_flags: list[str] = Field(default_factory=list)       # chunk ids with injection_flag
    route: dict = Field(default_factory=dict)                      # {model, reason, tier}
    model: str = ""
    fallback_events: list[str] = Field(default_factory=list)
    circuit_state: dict = Field(default_factory=dict)
    tokens: dict = Field(default_factory=dict)                     # {prompt, completion}
    cost_usd: float = 0.0
    verifier: dict = Field(default_factory=dict)                   # {verdict, pass_rate, support_mean, stripped, forged}
    guard: dict = Field(default_factory=dict)                      # {blocked, reasons}
    verdict: str = ""                                              # pass | fail | abstain | gated
    answered: bool = False                                         # a model draft was produced and verified
    latency_s: float = 0.0
    spans: list[Span] = Field(default_factory=list)
    stages_ms: dict = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    answer_preview: str = ""
