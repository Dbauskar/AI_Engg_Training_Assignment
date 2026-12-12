import os
import pytest
from src.config import load_models
from src.llm_client import complete

pytestmark = pytest.mark.live


@pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="no API key")
def test_live_roundtrip():
    r = complete(load_models().cheap, "Reply with one word.", "Say OK.")
    assert r.text and r.cost_usd >= 0
