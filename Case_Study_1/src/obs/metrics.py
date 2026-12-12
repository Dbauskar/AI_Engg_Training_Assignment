"""Metrics computed from the JSONL logs (traces, events, feedback). All functions are pure: lists of dicts in, plain values out."""
from __future__ import annotations
from collections import Counter, defaultdict


def _pct(xs, p):
    xs = sorted(xs)
    if not xs: return None
    i = (len(xs) - 1) * p; lo = int(i); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def _mean(xs):
    xs = list(xs); return sum(xs) / len(xs) if xs else None


def latency(traces: list[dict], by: str | None = None) -> dict:
    """P50/P95 end to end and per stage. `by`: None | 'version' | 'model'."""
    groups = defaultdict(list)
    for t in traces: groups[t.get(by, "all") if by else "all"].append(t)
    out = {}
    for g, ts in groups.items():
        stages = defaultdict(list)
        for t in ts:
            for k, v in t.get("stages_ms", {}).items(): stages[k].append(v)
        out[g] = dict(n=len(ts), p50_s=_pct([t["latency_s"] for t in ts], .5), p95_s=_pct([t["latency_s"] for t in ts], .95),
                      stages_ms={k: dict(p50=_pct(v, .5), p95=_pct(v, .95)) for k, v in stages.items()})
    return out


def quality(traces: list[dict]) -> dict:
    answered = [t for t in traces if t.get("verifier") and t["verifier"].get("verdict") != "abstain"]
    n = len(traces) or 1
    return dict(n=len(traces), verifier_pass_rate=_mean(t["verifier"]["pass_rate"] for t in answered),
                abstention_rate=sum(t["verdict"] in ("gated", "abstain") for t in traces) / n,
                conflict_rate=sum(bool(t.get("conflict")) for t in traces) / n)


def resilience(traces: list[dict], events: list[dict]) -> dict:
    n = len(traces) or 1
    kinds = Counter(e for t in traces for e in set(t.get("fallback_events", [])))
    ev = Counter(e["type"] for e in events)
    return dict(fallback_rate=sum(bool(t.get("fallback_events")) for t in traces) / n, fallback_by_type=dict(kinds),
                breaker_trips=ev.get("breaker_open", 0), rollbacks_auto=ev.get("rollback_auto", 0), rollbacks_manual=ev.get("rollback_manual", 0))


def router(traces: list[dict]) -> dict:
    n = len(traces) or 1
    mix = Counter((t.get("route") or {}).get("tier") or "unrouted" for t in traces if t.get("answered"))
    esc = sum(str((t.get("route") or {}).get("reason", "")).startswith("cascade") for t in traces)
    cost = sum(t.get("cost_usd", 0) for t in traces)
    strong = [t["route"]["cost_if_strong"] for t in traces if (t.get("route") or {}).get("cost_if_strong") is not None]
    sess = defaultdict(float)
    for t in traces: sess[t.get("session_id") or "none"] += t.get("cost_usd", 0)
    return dict(route_mix=dict(mix), escalation_rate=esc / n, cost_total=cost, cost_per_query=cost / n, cost_per_session=dict(sess),
                savings_vs_always_strong=(sum(strong) - cost) if len(strong) == len(traces) and strong else None)


def safety(traces: list[dict]) -> dict:
    reasons = Counter(r for t in traces for r in (t.get("guard") or {}).get("reasons", []))
    return dict(injection_flagged_queries=sum(bool(t.get("injection_flags")) for t in traces),
                guard_blocks=sum(bool((t.get("guard") or {}).get("blocked")) for t in traces), guard_reasons=dict(reasons),
                access_violations=sum(t["role"] == "L1" and any(c.get("access_tier") == "internal" for c in t.get("chunks", [])) for t in traces))


def business(traces: list[dict], feedback: list[dict]) -> dict:
    """Agent override rate (edit or reject) by version, route tier and confidence band. Latest feedback per trace wins."""
    last = {f["trace_id"]: f for f in feedback}
    rows = [(t, last[t["trace_id"]]["action"]) for t in traces if t["trace_id"] in last]
    def rate(key):
        g = defaultdict(list)
        for t, a in rows: g[key(t)].append(a != "approve")
        return {k: dict(n=len(v), override_rate=sum(v) / len(v)) for k, v in g.items()}
    return dict(feedback_n=len(rows), override_rate=_mean(a != "approve" for _, a in rows), by_version=rate(lambda t: t["version"]),
                by_route=rate(lambda t: (t.get("route") or {}).get("tier") or "unrouted"), by_confidence=rate(lambda t: t.get("confidence", "?")))


def summary(traces, events, feedback) -> dict:
    return dict(latency=latency(traces), latency_by_version=latency(traces, "version"), latency_by_model=latency(traces, "model"),
                quality=quality(traces), resilience=resilience(traces, events), router=router(traces), safety=safety(traces), business=business(traces, feedback))
