import json
import pytest
from src.obs import health, metrics
from src.obs.schema import TraceRecord
from src.obs.tracer import log_event, log_feedback, read_jsonl, redact, write_trace


def T(i, version="v2", pass_rate=1.0, lat=1.0, fb=(), blocked=False, verdict="pass", route=None, cost=0.001, conf="High", **kw):
    return dict(trace_id=f"t{i}", ts="2026-01-01T00:00:00", version=version, role="L1", query="q", verdict=verdict, answered=verdict != "gated",
                latency_s=lat, cost_usd=cost, fallback_events=list(fb), confidence=conf, route=route or {}, conflict=False, chunks=[],
                verifier={"verdict": verdict, "pass_rate": pass_rate} if verdict != "gated" else {}, guard={"blocked": blocked, "reasons": ["canary"] if blocked else []},
                stages_ms={"retrieve_dense": 10.0, "generate": 800.0}, model="m", **kw)


# ---------- tracer / schema
def test_trace_is_schema_validated_and_written(tmp_path):
    rec = write_trace(dict(trace_id="a", ts="x", version="v2", role="L1", query="q"))
    assert read_jsonl("traces.jsonl")[0]["trace_id"] == "a" and rec["verdict"] == ""
    with pytest.raises(Exception):
        write_trace(dict(trace_id="b"))                               # missing required fields


def test_secrets_are_redacted_in_every_log():
    write_trace(dict(trace_id="a", ts="x", version="v2", role="L1", query="my key sk-or-v1-abcdef123456 and Bearer abcdefghijklmnop"))
    log_event("x", detail="OPENROUTER_API_KEY=sk-or-v1-zzzz9999")
    raw = (read_jsonl("traces.jsonl") + read_jsonl("events.jsonl"))
    assert "sk-or-v1" not in json.dumps(raw) and "abcdefghijklmnop" not in json.dumps(raw) and "[REDACTED]" in json.dumps(raw)
    assert redact({"a": ["sk-or-v1-abc123"]}) == {"a": ["[REDACTED]"]}


def test_feedback_validates_action_and_links_trace():
    log_feedback("t1", "edit", reason="missing step", edited_text="x")
    assert read_jsonl("feedback.jsonl")[0]["trace_id"] == "t1"
    with pytest.raises(ValueError):
        log_feedback("t1", "maybe")


# ---------- metrics against hand calculations
def test_latency_percentiles_hand_calc():
    ts = [T(i, lat=l) for i, l in enumerate([1, 2, 3, 4])]
    r = metrics.latency(ts)["all"]
    assert r["p50_s"] == 2.5 and r["p95_s"] == pytest.approx(3.85) and r["stages_ms"]["generate"]["p50"] == 800


def test_quality_excludes_gated_and_abstained_from_pass_rate():
    ts = [T(1, pass_rate=1.0), T(2, pass_rate=0.5), T(3, verdict="gated"), T(4, verdict="abstain", pass_rate=1.0)]
    q = metrics.quality(ts)
    assert q["verifier_pass_rate"] == pytest.approx(0.75) and q["abstention_rate"] == 0.5


def test_resilience_and_safety_counts():
    ts = [T(1, fb=["fallback_llm"]), T(2), T(3, blocked=True, fb=["fallback_llm", "fallback_bm25"]), T(4)]
    r = metrics.resilience(ts, [dict(type="breaker_open"), dict(type="rollback_auto")])
    assert r["fallback_rate"] == 0.5 and r["fallback_by_type"] == {"fallback_llm": 2, "fallback_bm25": 1} and r["breaker_trips"] == 1 and r["rollbacks_auto"] == 1
    assert metrics.safety(ts)["guard_blocks"] == 1 and metrics.safety(ts)["guard_reasons"] == {"canary": 1}


def test_router_mix_escalation_and_cost():
    ts = [T(1, route=dict(tier="cheap", reason="default"), cost=0.001), T(2, route=dict(tier="strong", reason="cascade_verifier_fail"), cost=0.01), T(3, route=dict(tier="cheap"), cost=0.001)]
    r = metrics.router(ts)
    assert r["route_mix"] == {"cheap": 2, "strong": 1} and r["escalation_rate"] == pytest.approx(1 / 3) and r["cost_total"] == pytest.approx(0.012)


def test_business_override_rate_by_version_and_confidence():
    ts = [T(1, version="v1", conf="Low"), T(2, version="v2", conf="High"), T(3, version="v2", conf="High")]
    fb = [dict(trace_id="t1", action="reject"), dict(trace_id="t2", action="approve"), dict(trace_id="t3", action="edit"), dict(trace_id="t3", action="approve")]
    b = metrics.business(ts, fb)
    assert b["override_rate"] == pytest.approx(1 / 3) and b["by_version"]["v1"]["override_rate"] == 1 and b["by_version"]["v2"]["override_rate"] == 0 and b["by_confidence"]["Low"]["n"] == 1


# ---------- health monitor
CFG = health.load_cfg()


def window(**kw): return [T(i, **kw) for i in range(20)]


def test_healthy_window_is_green_no_rollback():
    r = health.evaluate(window(), "v2")
    assert r.status == "green" and not r.rollback and r.window_full


@pytest.mark.parametrize("kw,metric", [(dict(pass_rate=0.5), "verifier_pass_rate"), (dict(fb=["fallback_llm"]), "fallback_rate"), (dict(lat=9.0), "p95_latency_s"), (dict(blocked=True), "guard_blocks"), (dict(verdict="gated"), "abstention_rate")])
def test_each_threshold_triggers_red_and_rollback(kw, metric):
    r = health.evaluate(window(**kw), "v2")
    assert r.status == "red" and r.rollback and any(b.startswith(metric) for b in r.breaches)


def test_no_rollback_until_window_full():
    r = health.evaluate([T(i, pass_rate=0.1) for i in range(5)], "v2")
    assert r.status == "red" and not r.rollback and not r.window_full


def test_only_active_version_counts_and_window_is_most_recent():
    ts = [T(i, version="v2-bad", pass_rate=0.0) for i in range(20)] + window()
    assert health.evaluate(ts, "v2").status == "green"
    assert health.evaluate([T(i, pass_rate=0.0) for i in range(20)] + window(), "v2").status == "green"      # old bad queries fell out of the window


def test_amber_when_close_to_threshold():
    r = health.evaluate(window(pass_rate=0.88), "v2")                                                          # threshold 0.85, margin 10%
    assert r.status == "amber" and not r.rollback


def test_breaker_signal_after_three_consecutive_failures():
    ev = [dict(type="llm_failure", model="a")] * 2 + [dict(type="llm_success", model="a")] + [dict(type="llm_failure", model="a")] * 3 + [dict(type="llm_failure", model="b")] * 2
    assert health.breaker_signals(ev, 3) == ["a"]


def test_check_and_act_logs_event_and_calls_rollback():
    for t in window(pass_rate=0.2): write_trace(dict(trace_id=t["trace_id"], ts="x", version="v2", role="L1", query="q", verifier=t["verifier"], answered=True, latency_s=1.0))
    called = []
    rep = health.check_and_act("v2", lambda: called.append(1))
    assert rep.rollback and called and read_jsonl("events.jsonl")[-1]["type"] == "rollback_auto"
