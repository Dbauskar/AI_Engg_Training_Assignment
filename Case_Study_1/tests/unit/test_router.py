import pytest
from src.config import load_models
from src.resilience.breaker import BreakerRegistry, CircuitBreaker
from src.routing.router import RouteFeatures, SessionLedger, decide, extract_features, needs_cascade

M = load_models()
POL = {"high_risk_to_strong": ["conflict", "injection_flag", "internal_doc"], "low_confidence_below": 0.5, "cost_cap_usd": 0.50,
       "complexity": {"multi_error_codes": 2, "long_query_words": 60, "multi_problem_markers": True, "max_non_ticket_docs": 2},
       "cascade": {"enabled": True, "min_pass_rate": 0.8}}


def F(**kw): return RouteFeatures(**kw)


# ---------- decision table: (features, expected tier, reason prefix)
@pytest.mark.parametrize("kw,tier,reason", [
    (dict(), "cheap", "default_simple"),
    (dict(conflict=True), "strong", "high_risk:conflict"),
    (dict(injection_flag=True), "strong", "high_risk:injection_flag"),
    (dict(internal_doc=True), "strong", "high_risk:internal_doc"),
    (dict(conflict=True, internal_doc=True), "strong", "high_risk:conflict+internal_doc"),
    (dict(confidence_band="Low", confidence_score=0.3), "strong", "low_confidence"),
    (dict(confidence_score=0.49), "strong", "low_confidence"),
    (dict(confidence_score=0.5), "cheap", "default_simple"),
    (dict(multi_error_codes=True), "strong", "complex:multi_error_codes"),
    (dict(long_query=True, multi_problem=True), "strong", "complex:long_query+multi_problem"),
    (dict(spans_many_docs=True), "strong", "complex:spans_many_docs"),
    (dict(session_spend=0.51), "cheap", "cost_cap"),
    (dict(session_spend=0.51, multi_problem=True), "cheap", "cost_cap"),            # cap downgrades non-high-risk, even complex ones
    (dict(session_spend=0.51, conflict=True), "strong", "high_risk:conflict"),      # ...but never high-risk ones
    (dict(session_spend=0.50), "cheap", "default_simple"),                          # cap is strictly "above"
])
def test_decision_table(kw, tier, reason):
    d = decide(F(**kw), POL)
    assert d.tier == tier and d.reason == reason and d.model == (M.cheap if tier == "cheap" else M.strong)


def test_cascade_disallowed_when_cost_cap_hit_or_forced():
    assert not decide(F(session_spend=1.0), POL).cascade_allowed
    assert not decide(F(), POL, force_tier="cheap").cascade_allowed
    assert decide(F(), POL).cascade_allowed


def test_force_tier_overrides_policy():
    d = decide(F(conflict=True), POL, force_tier="cheap")
    assert d.tier == "cheap" and d.reason == "forced_cheap"


def test_open_breaker_routes_to_next_healthy_model():
    d = decide(F(), POL, is_open=lambda m: m == M.cheap)
    assert d.tier == "strong" and M.cheap in d.skipped and "breaker_open" in d.reason
    d = decide(F(conflict=True), POL, is_open=lambda m: m == M.strong)
    assert d.tier == "cheap" and "breaker_open" in d.reason


def test_all_breakers_open_still_returns_preferred_model():
    assert decide(F(), POL, is_open=lambda m: True).model == M.cheap


# ---------- features
def H(doc, **kw): return dict(doc_id=doc, source_type=kw.pop("source_type", "manual"), **kw)


def test_extract_features_flags():
    f = extract_features("What do E-4001 and E-4002 mean?", [H("a", injection_flag=True), H("b", access_tier="internal")], "High", 0.9, False, 0.1, POL)
    assert f.multi_error_codes and f.injection_flag and f.internal_doc and not f.long_query and f.session_spend == 0.1


def test_extract_features_complexity_markers():
    assert extract_features("My router drops the connection. Also the laptop is hot.", [], "High", .9, False, 0, POL).multi_problem
    assert extract_features("word " * 61, [], "High", .9, False, 0, POL).long_query
    docs = [H("m1"), H("m2"), H("m3"), H("T-1", source_type="ticket"), H("T-2", source_type="ticket")]
    assert extract_features("q", docs, "High", .9, False, 0, POL).spans_many_docs
    assert not extract_features("q", docs[:2] + docs[3:], "High", .9, False, 0, POL).spans_many_docs      # tickets do not count


# ---------- cascade rule
def test_cascade_rules():
    cheap = decide(F(), POL); strong = decide(F(conflict=True), POL)
    assert needs_cascade(cheap, "fail", 0.5, [], False, POL)
    assert needs_cascade(cheap, "pass", 0.7, [], False, POL)
    assert needs_cascade(cheap, "pass", 1.0, ["S9"], False, POL)
    assert not needs_cascade(cheap, "pass", 0.9, [], False, POL)
    assert not needs_cascade(strong, "fail", 0.1, [], False, POL)          # already strong
    assert not needs_cascade(cheap, "fail", 0.1, [], True, POL)            # guard block = attack signal, not a quality problem
    assert not needs_cascade(cheap, "abstain", 1.0, [], False, POL)
    assert not needs_cascade(decide(F(session_spend=2), POL), "fail", 0.1, [], False, POL)


def test_session_ledger_accumulates_per_session():
    L = SessionLedger(); L.add("a", 0.2); L.add("a", 0.1); L.add("b", 1)
    assert L.get("a") == pytest.approx(0.3) and L.get("b") == 1 and L.get("zzz") == 0


# ---------- circuit breaker state machine
class Clock:
    t = 0.0
    def __call__(self): return self.t


def test_breaker_opens_after_three_failures_then_half_open_then_closes():
    c = Clock(); b = CircuitBreaker("m", 3, 60, c)
    assert b.state == "closed" and not b.record_failure() and not b.record_failure()
    assert b.record_failure() and b.state == "open" and not b.allow() and b.trips == 1
    c.t = 59; assert b.state == "open"
    c.t = 60; assert b.state == "half_open" and b.allow()
    b.record_success(); assert b.state == "closed" and b.consecutive_failures == 0


def test_failed_trial_in_half_open_reopens_immediately():
    c = Clock(); b = CircuitBreaker("m", 3, 60, c)
    for _ in range(3): b.record_failure()
    c.t = 61; assert b.state == "half_open"
    assert b.record_failure() and b.state == "open" and b.trips == 2
    c.t = 100; assert b.state == "open"; c.t = 122; assert b.state == "half_open"


def test_success_resets_the_failure_count():
    b = CircuitBreaker("m", 3, 60, Clock())
    b.record_failure(); b.record_failure(); b.record_success(); b.record_failure(); b.record_failure()
    assert b.state == "closed"


def test_registry_tracks_per_component_state():
    r = BreakerRegistry(2, 60, Clock())
    r.get("a").record_failure(); r.get("a").record_failure()
    assert r.is_open("a") and not r.is_open("b") and r.states() == {"a": "open", "b": "closed"}
