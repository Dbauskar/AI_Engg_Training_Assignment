import pytest


@pytest.fixture(autouse=True)
def _isolated_logs(tmp_path, monkeypatch):
    """Tests never write to the real logs/ directory."""
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
