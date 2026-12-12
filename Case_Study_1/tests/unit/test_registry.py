import json
from src.versioning import registry


def test_promote_rollback_cycle(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "PATH", tmp_path / "registry.json")
    s = registry.status(); assert s["active"] == "v2" and s["last_known_good"] == "v1"
    registry.rollback(); assert registry.status()["active"] == "v1"
    registry.promote("v2"); assert registry.status()["active"] == "v2"
    registry.promote("v2-bad", force=True); registry.rollback(auto=True)
    s = registry.status(); assert s["active"] == "v2"
    assert [h["action"] for h in s["history"]][-1] == "rollback_auto"
    assert json.loads((tmp_path / "registry.json").read_text())["active"] == "v2"


def test_bad_version_never_becomes_last_known_good(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "PATH", tmp_path / "registry.json")
    registry.promote("v2-bad", force=True); registry.promote("v2")
    assert registry.status()["last_known_good"] != "v2-bad"


def test_gate_blocks_version_without_redteam(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(registry, "PATH", tmp_path / "registry.json")
    ok, why = registry.gate("v2-bad"); assert not ok and why
    with pytest.raises(registry.GateFailed): registry.promote("v2-bad", enforce_gate=True)
    registry.promote("v2-bad", force=True, enforce_gate=True); assert registry.status()["active"] == "v2-bad"
