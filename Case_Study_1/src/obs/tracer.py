"""JSONL tracing: logs/traces.jsonl, logs/events.jsonl, logs/feedback.jsonl. Secrets are redacted before anything is written.
Directory comes from $LOG_DIR (default <repo>/logs) so tests and demos can redirect it."""
from __future__ import annotations
import json, os, re, threading, time, uuid
from pathlib import Path
from ..config import ROOT
from .schema import TraceRecord

_lock = threading.Lock()
_SECRET = [re.compile(r"sk-or-v1-[A-Za-z0-9]+"), re.compile(r"sk-[A-Za-z0-9_-]{16,}"), re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}", re.I),
           re.compile(r"(OPENROUTER_API_KEY\s*[=:]\s*)\S+", re.I)]


def log_dir() -> Path:
    d = Path(os.environ.get("LOG_DIR", ROOT / "logs")); d.mkdir(parents=True, exist_ok=True); return d


def redact(obj):
    if isinstance(obj, str):
        for rx in _SECRET: obj = rx.sub(lambda m: (m.group(1) if rx.groups else "") + "[REDACTED]", obj)
        return obj
    if isinstance(obj, dict): return {k: redact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [redact(v) for v in obj]
    return obj


def _append(name: str, rec: dict) -> None:
    line = json.dumps(redact(rec), default=str)
    with _lock, (log_dir() / name).open("a") as f:
        f.write(line + "\n")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def write_trace(rec: dict) -> dict:
    rec = TraceRecord(**rec).model_dump()        # raises on schema violations
    _append("traces.jsonl", rec); return rec


def log_event(type: str, **data) -> dict:
    rec = dict(ts=now(), type=type, **data); _append("events.jsonl", rec); return rec


def log_feedback(trace_id: str, action: str, reason: str = "", edited_text: str = "", agent: str = "") -> dict:
    """action: approve | edit | reject. Linked to the trace by id."""
    if action not in ("approve", "edit", "reject"): raise ValueError(action)
    rec = dict(ts=now(), trace_id=trace_id, action=action, reason=reason, edited_text=edited_text, agent=agent)
    _append("feedback.jsonl", rec); return rec


def read_jsonl(name: str) -> list[dict]:
    p = log_dir() / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def build_trace(result, query: str, bundle_hash: str = "", extras: dict | None = None) -> dict:
    """Turn a pipeline Result into a trace dict with spans laid out in pipeline order."""
    d = result.draft
    order = ["input_guard", "access_filter", "retrieve_dense", "retrieve_bm25", "fuse", "rerank", "conflict_check"]
    stages = dict(result.stages_ms)
    if d is not None:
        stages.update({k: v for k, v in d.timings_ms.items() if k in ("generate", "verify", "output_guard")})
    spans, t = [], 0.0
    for name in order + ["gate", "route", "generate", "verify", "output_guard"]:
        if name in stages:
            spans.append(dict(name=name, start_ms=round(t, 2), duration_ms=round(stages[name], 2))); t += stages[name]
    chunks = [dict(chunk_id=h["chunk_id"], doc_id=h["doc_id"], access_tier=h.get("access_tier", "public"), score=h.get("score"), bm25=h.get("bm25"),
                   rrf=h.get("rrf"), rerank=h.get("rerank"), injection_flag=bool(h.get("injection_flag"))) for h in result.retrieved]
    rec = dict(trace_id=new_id(), ts=now(), version=result.version, bundle_hash=bundle_hash, role=result.role, query=query[:500],
               chunks=chunks, confidence=result.confidence, confidence_score=result.confidence_score, conflict=bool(result.conflict.get("conflict")),
               injection_flags=[c["chunk_id"] for c in chunks if c["injection_flag"]], model=result.model, verdict=result.verdict, answered=d is not None,
               latency_s=round(result.latency_s, 4), cost_usd=result.cost_usd, spans=spans, stages_ms={k: round(v, 2) for k, v in stages.items()},
               notes=list(result.notes), answer_preview=result.text[:300])
    if d is not None:
        v = d.verify
        rec.update(tokens=dict(prompt=d.llm.prompt_tokens, completion=d.llm.completion_tokens),
                   verifier=dict(verdict=v.verdict, pass_rate=v.pass_rate, support_mean=v.support_mean, stripped=len(v.stripped), forged=v.forged_ids),
                   guard=dict(blocked=d.guard.blocked, reasons=d.guard.reasons))
    rec.update(extras or {})
    return rec
