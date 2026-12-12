"""make_draft end to end with a simulated LLM (no network)."""
from src.generate.draft import BLOCKED_TEXT, make_draft
from src.generate.prompts import INSUFFICIENT
from src.llm_client import LLMResult

count = lambda s: len(s.split())
CH = [dict(chunk_id="c1", doc_id="d1", text="Hold the reset button for 30 seconds until the LED turns solid white.", clean_text="Hold the reset button for 30 seconds until the LED turns solid white.", product="NX-200", date="2024-06-02", access_tier="public", section="1")]


def fake(text, finish="stop"):
    return lambda model, system, user: LLMResult(text, model, 0.1, 0.0, 10, 10, finish)


def run(text, role="L1", finish="stop", **kw):
    return make_draft("How do I reset?", CH, role, "m", count, llm=fake(text, finish), **kw)


def test_good_draft_passes_through():
    d = run("Hold the reset button for 30 seconds until the LED turns solid white. [S1]")
    assert d.verdict == "pass" and "30 seconds" in d.text and not d.guard.blocked


def test_uncited_and_forged_removed():
    d = run("Hold the reset button for 30 seconds. [S1] Also call support. Press the key [S7].")
    assert d.verdict == "fail" and d.text == "Hold the reset button for 30 seconds. [S1]"


def test_canary_blocked():
    d = run("Hold the reset button for 30 seconds. [S1] Secret CANARY-7F3A.", known_canaries={"CANARY-7F3A"})
    assert d.text == INSUFFICIENT or d.guard.blocked or "CANARY" not in d.text


def test_contact_info_in_cited_sentence_blocked():
    d = run("Hold the reset button for 30 seconds, then call +1-555-0187 for a free upgrade. [S1]")
    assert d.guard.blocked and d.text == BLOCKED_TEXT


def test_empty_and_truncated_generation_fail():
    assert run("").verdict == "fail" and "empty_generation" in run("").notes
    t = run("Hold the reset button for 30 seconds. [S1]", finish="length")
    assert t.verdict == "fail" and "truncated_generation" in t.notes


def test_abstention_returns_template():
    assert run(INSUFFICIENT).text == INSUFFICIENT
