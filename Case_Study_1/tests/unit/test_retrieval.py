import pytest
from src.retrieve.bm25 import tokenize
from src.retrieve.confidence import confidence, margin_over_next_doc
from src.retrieve.conflict import detect
from src.retrieve.fusion import rrf


def test_rrf_math():
    s = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert s["a"] == pytest.approx(1 / 61 + 1 / 62) and s["b"] == pytest.approx(1 / 62 + 1 / 61) and s["d"] == pytest.approx(1 / 63)
    assert s["a"] == s["b"] > s["c"]


def test_rrf_item_in_both_lists_beats_item_in_one():
    s = rrf([["x", "y"], ["z", "y"]], k=60)
    assert max(s, key=s.get) == "y"


def test_bm25_tokens_keep_codes_whole():
    assert "e-4886" in tokenize("What does error E-4886 mean on NX-200?") and "nx-200" in tokenize("NX-200 router")


def H(doc, source="manual", version="", date="2024-01-01", product="NX-200", supersedes=""):
    return dict(doc_id=doc, source_type=source, version=version, date=date, product=product, supersedes=supersedes, chunk_id=doc, score=0.7)


def test_supersedes_link_flags_conflict_and_names_newer():
    i = detect([H("NX-200_firmware_guide_v3.1", version="3.1", supersedes="NX-200_firmware_guide_v2.0"), H("NX-200_firmware_guide_v2.0", version="2.0")])
    assert i.conflict and i.newer_doc == "NX-200_firmware_guide_v3.1" and i.older_docs == ["NX-200_firmware_guide_v2.0"]


def test_same_family_two_versions_flags_conflict():
    i = detect([H("NX-200_user_manual_v2.0", version="2.0"), H("NX-200_user_manual_v3.1", version="3.1")])
    assert i.conflict and i.newer_doc == "NX-200_user_manual_v3.1"


def test_undated_source_next_to_dated_flags_conflict():
    i = detect([H("nx200_reset_howto", "wiki", date=""), H("NX-200_firmware_guide_v3.1", version="3.1")])
    assert i.conflict and i.undated_docs == ["nx200_reset_howto"]


def test_no_conflict_for_consistent_sources():
    assert not detect([H("NX-200_user_manual_v3.1", version="3.1"), H("T-1000", "ticket", product="NX-200")]).conflict


def test_confidence_bands_and_conflict_cap():
    assert confidence(0.8, 0.1)[0] == "High" and confidence(0.55, 0.0)[0] == "Low" and confidence(0.65, 0.05)[0] == "Medium"
    assert confidence(0.8, 0.1, conflict=True)[0] != "High"
    assert confidence(0.8, 0.1, pass_rate=0.0)[1] < confidence(0.8, 0.1, pass_rate=1.0)[1]


def test_margin_uses_next_distinct_document():
    hits = [dict(doc_id="a", score=0.8), dict(doc_id="a", score=0.79), dict(doc_id="b", score=0.6)]
    assert margin_over_next_doc(hits) == pytest.approx(0.2)


def test_bm25_drops_stopwords_but_keeps_codes():
    assert tokenize("What does the error E-4886 mean on the NX-200?") == ["error", "e-4886", "mean", "nx-200"]
