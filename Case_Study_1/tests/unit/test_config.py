import pytest
from src import config


def test_models_yaml_loads():
    m = config.load_models()
    assert m.cheap and m.strong
    assert m.fallback["cheap"].split("/")[0] != m.cheap.split("/")[0]
    assert m.fallback["strong"].split("/")[0] != m.strong.split("/")[0]


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        config.openrouter_api_key()


def test_key_read_from_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert config.openrouter_api_key() == "sk-test"
