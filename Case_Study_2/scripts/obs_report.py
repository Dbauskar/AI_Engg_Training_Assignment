"""Observability report from a JSONL trace: latency, routes, tool health, fallbacks, guard hits, cost, SLO alerts."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from collections import Counter
from fraudcopilot.observability import summarize


def report(events, title="trace"):
    m = summarize(events); print(f"=== OBSERVABILITY REPORT: {title} ({m['runs']} runs) ===")
    print(f"decisions        {m['decisions']}\nby version       {m['by_version']}\nroutes           {m['route']}")
    print(f"latency          p50 {m['p50_s']}s  p95 {m['p95_s']}s   (SLO < 60s)\ncost             ${m['total_cost_usd']}")
    print(f"tool calls       {m['tool_calls']}\ntool error rate  {m['tool_error_rate']:.1%}\nfallbacks        {m['fallbacks']}  (rate {m['fallback_rate']:.1%})")
    print(f"guard blocks     {m['guard_blocks']}   injection flags {m['injection_flags']}   refine loops {m['refine_loops']}")
    heals = Counter(e["stage"] for e in events if e["type"] == "heal"); cyc = Counter(e["action"] for e in events if e["type"] == "review_cycle")
    print(f"self-healing     {dict(heals)}   analyst review actions {dict(cyc)}   cap reached {sum(e['type'] == 'review_cap_reached' for e in events)}")
    ctxs = [e for e in events if e["type"] == "context"]
    if ctxs: print(f"context budget   avg {sum(e['chars'] for e in ctxs) / len(ctxs):.0f}/{ctxs[0]['budget']} chars, dropped sections: {sum(bool(e['dropped']) for e in ctxs)}")
    print("SLO ALERTS       " + ("; ".join(m["slo_alerts"]) if m["slo_alerts"] else "none (all SLOs met)")); return m


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "trace_eval_test.jsonl")
    report([json.loads(l) for l in open(path)], os.path.basename(path))
