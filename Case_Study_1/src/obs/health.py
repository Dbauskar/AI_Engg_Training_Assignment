"""Health monitor: rolling-window thresholds over the active version's traces -> red/amber/green badge, rollback decision and
circuit-breaker signals. Thresholds live in configs/health.yaml."""
from __future__ import annotations
from dataclasses import dataclass, field
import yaml
from ..config import ROOT
from .metrics import _mean, _pct
from .tracer import log_event, read_jsonl


@dataclass
class HealthReport:
    version: str
    status: str                       # green | amber | red
    n: int
    window: int
    window_full: bool
    metrics: dict
    breaches: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rollback: bool = False
    breaker_signals: list[str] = field(default_factory=list)


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs/health.yaml").read_text())


def window_metrics(traces: list[dict]) -> dict:
    answered = [t for t in traces if t.get("verifier") and t["verifier"].get("verdict") != "abstain"]
    n = len(traces) or 1
    return dict(verifier_pass_rate=_mean(t["verifier"]["pass_rate"] for t in answered),
                fallback_rate=sum(bool(t.get("fallback_events")) for t in traces) / n,
                p95_latency_s=_pct([t["latency_s"] for t in traces], .95),
                abstention_rate=sum(t.get("verdict") in ("gated", "abstain") for t in traces) / n,
                guard_blocks=sum(bool((t.get("guard") or {}).get("blocked")) for t in traces))


def breaker_signals(events: list[dict], failures: int = 3) -> list[str]:
    """Models whose most recent `failures` LLM events are all failures (events: llm_failure / llm_success with a `model` field)."""
    last: dict[str, list[bool]] = {}
    for e in events:
        if e["type"] in ("llm_failure", "llm_success"): last.setdefault(e["model"], []).append(e["type"] == "llm_failure")
    return sorted(m for m, seq in last.items() if len(seq) >= failures and all(seq[-failures:]))


def evaluate(traces: list[dict], version: str, events: list[dict] | None = None, cfg: dict | None = None) -> HealthReport:
    cfg = cfg or load_cfg(); w = cfg["window"]; margin = cfg["amber_margin"]
    recent = [t for t in traces if t["version"] == version][-w:]
    m = window_metrics(recent)
    breaches, warns = [], []
    for name, rule in cfg["thresholds"].items():
        v = m.get(name)
        if v is None: continue
        if "min" in rule:
            if v < rule["min"]: breaches.append(f"{name}={v:.3f} < {rule['min']}")
            elif v < rule["min"] * (1 + margin): warns.append(f"{name}={v:.3f} close to {rule['min']}")
        if "max" in rule:
            if v > rule["max"]: breaches.append(f"{name}={v:.3f} > {rule['max']}")
            elif v > rule["max"] * (1 - margin): warns.append(f"{name}={v:.3f} close to {rule['max']}")
    full = len(recent) >= w
    status = "red" if breaches else "amber" if warns else "green"
    return HealthReport(version, status, len(recent), w, full, m, breaches, warns, rollback=bool(breaches) and full,
                        breaker_signals=breaker_signals(events or [], cfg["breaker"]["failures"]))


def check_and_act(version: str, rollback_fn=None) -> HealthReport:
    """Read the logs, evaluate the active version and, on a full-window breach, log `rollback_auto` and call `rollback_fn()` (the registry)."""
    rep = evaluate(read_jsonl("traces.jsonl"), version, read_jsonl("events.jsonl"))
    if rep.rollback:
        log_event("rollback_auto", version=version, breaches=rep.breaches, window=rep.window)
        if rollback_fn: rollback_fn()
    return rep
