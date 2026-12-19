"""Structured tracing + metrics. Every tool call, model call, route, guard hit and fallback is an event."""
import json, os, itertools, time
from collections import Counter

_ids = itertools.count(1)


class Tracer:
    def __init__(self, path=None):
        self.path, self.events = path, []
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "w").close()

    def start(self, alert_id, version):
        rid = f"run-{next(_ids):05d}"; self.emit(rid, "run_start", alert_id=alert_id, version=version); return rid

    def emit(self, run_id, type_, **kw):
        e = {"run_id": run_id, "type": type_, "t": round(time.time(), 4), **kw}
        self.events.append(e)
        if self.path:
            with open(self.path, "a") as f: f.write(json.dumps(e, default=str) + "\n")
        return e

    def run_events(self, run_id): return [e for e in self.events if e["run_id"] == run_id]


def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else 0.0


def summarize(events):
    ends = [e for e in events if e["type"] == "run_end"]
    tools = [e for e in events if e["type"] == "tool_call"]
    lat = [e["latency_ms"] / 1000 for e in ends]
    m = {"runs": len(ends), "by_version": dict(Counter(e["version"] for e in ends)),
         "route": dict(Counter(e.get("route", "-") for e in ends)),
         "tool_calls": dict(Counter(e["tool"] for e in tools)),
         "tool_error_rate": round(sum(1 for e in tools if not e["ok"]) / max(1, len(tools)), 4),
         "fallbacks": dict(Counter(e["reason"] for e in events if e["type"] == "fallback")),
         "fallback_rate": round(sum(1 for e in ends if e.get("degraded")) / max(1, len(ends)), 4),
         "guard_blocks": sum(1 for e in events if e["type"] == "guard_block"),
         "injection_flags": sum(1 for e in events if e["type"] == "injection_flag"),
         "refine_loops": sum(1 for e in events if e["type"] == "refine"),
         "p50_s": round(pct(lat, 50), 2), "p95_s": round(pct(lat, 95), 2),
         "total_cost_usd": round(sum(e["cost"] for e in ends), 4),
         "decisions": dict(Counter(e["rec"] for e in ends))}
    m["slo_alerts"] = [msg for ok, msg in [
        (m["p95_s"] < 60, f"p95 latency {m['p95_s']}s breaches 60s SLO"),
        (m["fallback_rate"] <= 0.10, f"fallback rate {m['fallback_rate']:.0%} > 10%"),
        (m["tool_error_rate"] <= 0.05, f"tool error rate {m['tool_error_rate']:.0%} > 5%")] if not ok]
    return m
