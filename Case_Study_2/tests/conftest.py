import os, sys, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.pop("COPILOT_LLM", None)     # tests always use the deterministic simulation
from fraudcopilot.tools import Systems, Faults, Breaker
from fraudcopilot.observability import Tracer
from fraudcopilot import loops


@pytest.fixture(scope="session")
def S(): return Systems()


@pytest.fixture
def env(tmp_path):
    loops.REGRESSION_LOG = str(tmp_path / "reg.jsonl")
    return Tracer(), Faults(), Breaker()


def pick(S, scenario, split="test"): return next(a for a in S.alerts if a["scenario"] == scenario and not a["adversarial"] and a["split"] == split)
