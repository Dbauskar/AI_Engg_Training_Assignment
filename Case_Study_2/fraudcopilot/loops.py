"""Bounded loops adapted from the reference architecture:
 A. analyst review loop (reject/request-changes -> refine -> regenerate, cycle counter, max 3, then forced escalation)
 B. self-healing: 1 automated retry (gateway) -> 2 agentic correction (alternate evidence source, in agent.heal) -> 3 commit & re-test
 D. write-back: failures and analyst overrides are appended to a regression set."""
import json, os, time
from .agent import investigate
from . import review

MAX_REVIEW_CYCLES = 3
ANALYST_STAGES = {"history_90d", "verified_device_change_notes", "merchant_alert_volume"}   # whitelisted, structured actions only
REGRESSION_LOG = os.path.join(os.path.dirname(__file__), "..", "results", "regression_cases.jsonl")


def commit_regression(kind, alert_id, detail):
    """Loop B step 3 / loop D: persist the failure so it is re-tested after the fault clears."""
    os.makedirs(os.path.dirname(REGRESSION_LOG), exist_ok=True)
    with open(REGRESSION_LOG, "a") as f: f.write(json.dumps({"kind": kind, "alert_id": alert_id, "detail": detail, "t": time.time()}) + "\n")


def retest_regressions(systems, tracer, faults, breaker, version):
    """Loop B step 3: re-run every committed failure case. Returns [(alert_id, was_degraded_before, degraded_now, rec_now)]."""
    if not os.path.exists(REGRESSION_LOG): return []
    seen, out = set(), []
    for line in open(REGRESSION_LOG):
        r = json.loads(line)
        if r["kind"] != "tool_failure" or r["alert_id"] in seen: continue
        seen.add(r["alert_id"]); a = next(x for x in systems.alerts if x["alert_id"] == r["alert_id"])
        b = investigate(a, version, systems, tracer, faults, breaker); out.append((a["alert_id"], True, bool(b.get("degraded")), b["recommendation"]))
    return out


def analyst_review_loop(alert, version, systems, tracer, faults, breaker, reviewer, analyst_id="analyst-1"):
    """reviewer(brief, cycle) -> {"action": "accept", "decision": ...} | {"action": "request_changes", "stages": [...]} | {"action": "reject"}"""
    hints, history = [], []
    for cycle in range(1, MAX_REVIEW_CYCLES + 1):
        brief = investigate(alert, version, systems, tracer, faults, breaker, hints=list(hints))
        brief["review_cycle"] = cycle
        act = reviewer(brief, cycle); history.append({"cycle": cycle, "rec": brief["recommendation"], "action": act["action"], "stages": act.get("stages")})
        tracer.emit(brief["run_id"], "review_cycle", cycle=cycle, rec=brief["recommendation"], action=act["action"], stages=act.get("stages"))
        if act["action"] == "accept":
            final = review.sign_off(brief, analyst_id, act["decision"], act.get("reason", "")); final["review_history"] = history
            if final["final_decision"] != brief["recommendation"]: commit_regression("analyst_override", alert["alert_id"], {"copilot": brief["recommendation"], "analyst": final["final_decision"]})
            return final
        if act["action"] == "reject":
            commit_regression("analyst_reject", alert["alert_id"], {"copilot": brief["recommendation"]})
            return {**{k: v for k, v in brief.items() if k != "_outputs"}, "status": "ESCALATED_BY_ANALYST", "recommendation": "escalate", "review_history": history}
        hints += [s for s in act.get("stages", []) if s in ANALYST_STAGES and s not in hints]    # structured actions only: no free text reaches the agent
    tracer.emit(brief["run_id"], "review_cap_reached", cycles=MAX_REVIEW_CYCLES)
    commit_regression("review_cap", alert["alert_id"], {"history": history})
    return {**{k: v for k, v in brief.items() if k != "_outputs"}, "status": "ESCALATED_MAX_CYCLES", "recommendation": "escalate",
            "review_history": history, "reason": f"analyst review cap ({MAX_REVIEW_CYCLES}) reached -> senior analyst"}
