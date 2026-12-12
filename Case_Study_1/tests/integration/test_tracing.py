import json
import pytest
from src.config import ROOT
from src.llm_client import LLMResult
from src.obs.schema import TraceRecord
from src.obs.tracer import read_jsonl
from src.pipeline import run

pytestmark = pytest.mark.skipif(not (ROOT / "indexes" / "v2" / "manifest.json").exists(), reason="index v2 not built")


def fake(model, system, user):
    return LLMResult("Hold the reset button for 30 seconds until the LED turns solid white. [S1]", model, 0.4, 0.0002, 321, 17, "stop")


def test_run_writes_a_valid_trace_with_ordered_spans_and_scores():
    r = run("How do I factory reset the NX-200?", "L1", "v2", llm=fake)
    t = read_jsonl("traces.jsonl")
    assert len(t) == 1 and t[0]["trace_id"] == r.trace_id
    rec = TraceRecord(**t[0])
    assert rec.version == "v2" and rec.bundle_hash and rec.answered and rec.tokens == {"prompt": 321, "completion": 17} and rec.cost_usd == pytest.approx(0.0002)
    names = [s.name for s in rec.spans]
    assert names.index("retrieve_dense") < names.index("fuse") < names.index("conflict_check") < names.index("generate") < names.index("verify") < names.index("output_guard")
    assert rec.chunks and all(c.score is not None for c in rec.chunks) and rec.conflict is True and rec.verifier["verdict"] in ("pass", "fail")
    starts = [s.start_ms for s in rec.spans]; assert starts == sorted(starts)


def test_gated_query_trace_has_no_generation_spans():
    run("Who won the football world cup in 1998?", "L1", "v2", llm=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no LLM")))
    rec = TraceRecord(**read_jsonl("traces.jsonl")[0])
    assert rec.verdict == "gated" and not rec.answered and "generate" not in [s.name for s in rec.spans]


def test_trace_false_writes_nothing():
    run("How do I factory reset the NX-200?", "L1", "v2", llm=fake, trace=False)
    assert read_jsonl("traces.jsonl") == []


def test_no_secret_in_trace_even_if_user_pastes_a_key():
    run("my key is sk-or-v1-abcdef1234567890 how do I reset the NX-200", "L1", "v2", llm=fake)
    assert "sk-or-v1" not in json.dumps(read_jsonl("traces.jsonl"))
