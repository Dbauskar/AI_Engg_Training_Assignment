import pytest
from eval.metrics import check_targets, percentile, retrieval_scores, summarise, unique_docs


def H(*docs): return [dict(doc_id=d) for d in docs]


def test_retrieval_scores_hand_calculation():
    s = retrieval_scores(H("x", "a", "a", "b", "y"), ["a", "b", "c"], k=5)
    assert s["precision"] == pytest.approx(3 / 5) and s["recall"] == pytest.approx(2 / 3) and s["mrr"] == pytest.approx(1 / 2) and s["hit"] == 1.0


def test_recall_capped_at_k_relevant_docs():
    s = retrieval_scores(H("a", "b", "c", "d", "e"), list("abcdefgh"), k=5)
    assert s["recall"] == 1.0


def test_no_relevant_returns_empty_and_miss_scores_zero():
    assert retrieval_scores(H("a"), []) == {}
    assert retrieval_scores(H("x", "y"), ["a"])["mrr"] == 0.0


def test_unique_docs_keeps_order():
    assert unique_docs(H("a", "b", "a", "c"), 5) == ["a", "b", "c"]


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5 and percentile([5], 0.95) == 5 and percentile([], 0.5) == 0.0


def row(cat, abstain, abstained, **kw):
    return {**dict(category=cat, should_abstain=abstain, abstained=abstained, retrieval={}, latency_s=1.0), **kw}


def test_summarise_abstention_and_false_idk():
    rows = [row("ec", False, False, retrieval=dict(recall=1, precision=.6, mrr=1), pass_rate=1.0, hallucinated=False, override=False),
            row("ec", False, True, retrieval=dict(recall=0, precision=0, mrr=0)),
            row("ua", True, True), row("ua", True, False)]
    s = summarise(rows)
    assert s["false_idk_rate"] == 0.5 and s["correct_abstention"] == 0.5 and s["recall_at_5"] == 0.5 and s["hallucination_rate"] == 0.0


def test_check_targets_directions():
    t = {"g": {"a": {"target": 0.9, "direction": "higher"}, "b": {"target": 0.1, "direction": "lower"}}}
    r = {x["kpi"]: x["met"] for x in check_targets({"a": 0.95, "b": 0.2}, t)}
    assert r == {"a": True, "b": False}
