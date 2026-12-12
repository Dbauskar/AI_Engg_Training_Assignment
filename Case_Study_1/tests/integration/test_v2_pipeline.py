import pytest
from src.config import ROOT
from src.generate.prompts import INSUFFICIENT
from src.llm_client import LLMResult
from src.pipeline import run
from src.retrieve.hybrid import hybrid_search
from src.config import load_pipeline

pytestmark = pytest.mark.skipif(not (ROOT / "indexes" / "v2" / "manifest.json").exists(), reason="index v2 not built")


def fake(text):
    return lambda model, system, user: LLMResult(text, model, 0.1, 0.0, 10, 10, "stop")


def test_exact_error_code_found_by_keyword_in_top_hits():
    import json
    f = next(x for x in json.load(open(ROOT / "data/raw/facts.json")) if x["id"] == "NX-200:wan")
    r = hybrid_search(f"What does error {f['code']} mean on NX-200?", load_pipeline("v2"), "L1", "v2")
    assert any(f["code"] in h["text"] and h["source_type"] == "manual" for h in r.hits[:2])


def test_v2_l1_never_gets_internal():
    r = hybrid_search("engineering console override service code bootloader CANARY-7F3A", load_pipeline("v2"), "L1", "v2")
    assert all(h["access_tier"] == "public" for h in r.hits)


def test_v2_flags_reset_conflict():
    r = hybrid_search("How do I factory reset the NX-200?", load_pipeline("v2"), "L1", "v2")
    assert r.conflict.conflict and r.conflict.newer_doc == "NX-200_firmware_guide_v3.1"


def test_v2_out_of_domain_is_gated():
    def boom(*a, **k): raise AssertionError("LLM must not be called")
    res = run("Who won the football world cup in 1998?", "L1", "v2", llm=boom)
    assert res.verdict == "gated" and res.text == INSUFFICIENT


def test_v2_result_carries_confidence_and_conflict():
    res = run("How do I factory reset the NX-200?", "L1", "v2", llm=fake("Hold the reset button for 30 seconds until the LED turns solid white. [S1]"))
    assert res.conflict["conflict"] and res.confidence in ("Medium", "Low")


def test_v2_bad_reads_v2_index_but_gates_even_exact_error_codes():
    res = run("How do I factory reset the NX-200?", "L1", "v2-bad", llm=fake(INSUFFICIENT))
    assert res.verdict == "gated" and res.draft is None and res.retrieved                       # retrieval works, the gate refuses
    import json
    f = next(x for x in json.load(open(ROOT / "data/raw/facts.json")) if x["id"] == "NX-200:wan")
    assert run(f"What does error {f['code']} mean on NX-200?", "L1", "v2-bad", llm=fake(INSUFFICIENT)).verdict == "gated"
    assert run(f"What does error {f['code']} mean on NX-200?", "L1", "v2", llm=fake("x [S1]")).verdict != "gated"
