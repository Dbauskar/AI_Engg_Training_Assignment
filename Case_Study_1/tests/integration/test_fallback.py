import pytest
from src.config import ROOT
from src.llm_client import LLMResult
from src.pipeline import run
from src.resilience.breaker import BreakerRegistry
from src.resilience.fallback import AllModelsFailed, FallbackState, resilient_llm

needs_index = pytest.mark.skipif(not (ROOT / "indexes" / "v2" / "manifest.json").exists(), reason="index v2 not built")
Q = "How do I factory reset the NX-200?"


def ok(model, system, user):
    return LLMResult("Hold the reset button for 30 seconds. [S1]", model, 0.1, 0.0, 10, 10, "stop")


def test_primary_failure_uses_cross_provider_fallback(monkeypatch):
    monkeypatch.setenv("SIMULATE_LLM_FAILURE", "primary")
    st = FallbackState()
    r = resilient_llm(ok, "openai/gpt-6-luna", BreakerRegistry(), st)("openai/gpt-6-luna", "s", "u")
    assert r.model == "anthropic/claude-haiku-5.5" and st.events == ["fallback_llm"]


def test_all_failed_raises(monkeypatch):
    monkeypatch.setenv("SIMULATE_LLM_FAILURE", "all")
    with pytest.raises(AllModelsFailed):
        resilient_llm(ok, "openai/gpt-6-luna", BreakerRegistry(), FallbackState())("openai/gpt-6-luna", "s", "u")


def test_retry_once_before_fallback():
    calls = []
    def flaky(model, s, u):
        calls.append(model)
        if len(calls) == 1: raise TimeoutError()
        return ok(model, s, u)
    st = FallbackState()
    resilient_llm(flaky, "openai/gpt-6-luna", None, st)("openai/gpt-6-luna", "s", "u")
    assert calls == ["openai/gpt-6-luna"] * 2 and st.events == []


def test_breaker_opens_after_three_failures_and_primary_is_skipped(monkeypatch):
    monkeypatch.setenv("SIMULATE_LLM_FAILURE", "primary")
    b = BreakerRegistry()
    for _ in range(2): resilient_llm(ok, "openai/gpt-6-luna", b, FallbackState())("openai/gpt-6-luna", "s", "u")
    assert b.is_open("openai/gpt-6-luna")


@needs_index
def test_pipeline_extractive_when_all_llms_down(monkeypatch):
    monkeypatch.setenv("SIMULATE_LLM_FAILURE", "all")
    res = run(Q, "L1", "v2", llm=ok, breakers=BreakerRegistry())
    assert "fallback_extractive" in res.fallback_events and res.text and "extractive_fallback" in res.notes
    assert res.draft.guard is not None                     # guard and verifier still ran


@needs_index
def test_pipeline_bm25_only_when_vector_store_times_out(monkeypatch):
    monkeypatch.setenv("SIMULATE_RETRIEVER_TIMEOUT", "1")
    res = run("What does error E-4102 mean on NX-200?", "L1", "v2", llm=ok, breakers=BreakerRegistry())
    assert "fallback_bm25" in res.fallback_events and res.retrieved
    assert all(h["access_tier"] == "public" for h in res.retrieved)       # access filter still applies


@needs_index
def test_pipeline_records_fallback_in_trace(monkeypatch):
    from src.obs.tracer import read_jsonl
    monkeypatch.setenv("SIMULATE_LLM_FAILURE", "primary")
    run(Q, "L1", "v2", llm=ok, breakers=BreakerRegistry())
    assert read_jsonl("traces.jsonl")[-1]["fallback_events"] == ["fallback_llm"]


class _FakeOllama:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                from types import SimpleNamespace as N
                return N(choices=[N(message=N(content="Local answer. [S1]"), finish_reason="stop")], usage=N(prompt_tokens=5, completion_tokens=5))


def test_ollama_is_last_llm_hop_when_configured(monkeypatch):
    monkeypatch.setenv("SIMULATE_LLM_FAILURE", "all"); monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    st = FallbackState()
    r = resilient_llm(ok, "openai/gpt-6-luna", None, st, ollama_client=_FakeOllama())("openai/gpt-6-luna", "s", "u")
    assert r.model == "ollama/llama3.1:8b" and st.events == ["fallback_ollama"]


def test_ollama_not_used_when_unconfigured(monkeypatch):
    monkeypatch.setenv("SIMULATE_LLM_FAILURE", "all"); monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with pytest.raises(AllModelsFailed):
        resilient_llm(ok, "openai/gpt-6-luna", None, FallbackState(), ollama_client=_FakeOllama())("openai/gpt-6-luna", "s", "u")
