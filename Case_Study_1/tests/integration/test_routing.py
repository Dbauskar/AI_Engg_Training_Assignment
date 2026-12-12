import re
import pytest
from src.config import ROOT, load_models
from src.llm_client import LLMResult
from src.pipeline import run
from src.resilience.breaker import BreakerRegistry
from src.routing.router import SessionLedger
from src.obs.tracer import read_jsonl

pytestmark = pytest.mark.skipif(not (ROOT / "indexes" / "v2" / "manifest.json").exists(), reason="index v2 not built")
M = load_models()
GOOD = "Hold the reset button for 30 seconds until the LED turns solid white. [S1]"
BAD = "The router will explode and requires a new quantum chipset [S1]."          # cited but unsupported -> verifier fail
SIMPLE = "My NX-200 keeps dropping the connection to my internet provider, what should I do?"


class Fake:
    def __init__(self, by_model): self.by_model, self.calls = by_model, []
    def __call__(self, model, system, user):
        self.calls.append(model)
        src = re.search(r"<source id=\"S1\"[^>]*>\n(.*?)\n</source>", user, re.S).group(1)
        grounded = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", src))[0] + " [S1]"          # first sentence of S1, one line: always supported
        return LLMResult(self.by_model.get(model, grounded), model, 0.1, 0.001 if model == M.cheap else 0.02, 100, 20, "stop")


def go(q, llm, **kw):
    return run(q, "L1", "v2", llm=llm, breakers=kw.pop("breakers", BreakerRegistry()), ledger=kw.pop("ledger", SessionLedger()), **kw)


def test_simple_query_goes_cheap():
    f = Fake({}); r = go(SIMPLE, f)
    assert r.route["tier"] == "cheap" and r.route["reason"] == "default_simple" and f.calls == [M.cheap]


def test_conflict_query_goes_strong():
    f = Fake({}); r = go("How do I factory reset the NX-200?", f)
    assert r.route["tier"] == "strong" and r.route["reason"].startswith("high_risk:conflict") and f.calls == [M.strong]


def test_failed_cheap_draft_cascades_to_strong_once():
    f = Fake({M.cheap: BAD}); r = go(SIMPLE, f)
    assert f.calls == [M.cheap, M.strong] and r.route["cascade"] and r.route["reason"] == "cascade_verifier_fail" and r.model == M.strong
    assert r.cost_usd == pytest.approx(0.021) and [a["model"] for a in r.route["attempts"]] == [M.cheap, M.strong]


def test_cost_cap_downgrades_and_skips_cascade():
    L = SessionLedger(); L.add("s1", 0.60)
    f = Fake({M.cheap: BAD}); r = go(SIMPLE, f, ledger=L, session_id="s1")
    assert r.route["reason"] == "cost_cap" and f.calls == [M.cheap] and not r.route["cascade"]


def test_ledger_accumulates_across_queries():
    L = SessionLedger(); go(SIMPLE, Fake({}), ledger=L, session_id="s9"); go(SIMPLE, Fake({}), ledger=L, session_id="s9")
    assert L.get("s9") == pytest.approx(0.002)


def test_open_breaker_reroutes_and_policies_force_models():
    B = BreakerRegistry(1, 60); B.get(M.cheap).record_failure()
    f = Fake({}); r = go(SIMPLE, f, breakers=B)
    assert f.calls == [M.strong] and "breaker_open" in r.route["reason"]
    assert go(SIMPLE, Fake({}), policy="always_strong").route["tier"] == "strong"
    assert go("How do I factory reset the NX-200?", Fake({}), policy="always_cheap").route["tier"] == "cheap"


def test_route_is_in_the_trace_with_features():
    go(SIMPLE, Fake({}))
    t = read_jsonl("traces.jsonl")[-1]
    assert t["route"]["tier"] == "cheap" and "features" in t["route"] and t["route"]["cost_if_strong"] > 0 and t["circuit_state"] is not None
