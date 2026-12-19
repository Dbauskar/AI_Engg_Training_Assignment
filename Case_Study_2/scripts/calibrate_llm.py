"""Calibrate thresholds for the REAL models on the DEV split only. Real calls are cached (results/llm_cache.json), so the
grid search re-uses them at no extra cost. Writes results/calibration_llm.json"""
import itertools, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["COPILOT_LLM"] = "llm"
from fraudcopilot.tools import Systems, Faults, Breaker
from fraudcopilot.observability import Tracer
from fraudcopilot.evaluation import run_all, metrics
S = Systems(); dev = [a for a in S.alerts if a["split"] == "dev"]
grid, rows = [], []
print("populating real-model cache on dev (v3 pipeline) ...", flush=True)
for a in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60], [0.70, 0.80, 0.90]:
    pass
for ap, de in itertools.product([0.10, 0.20, 0.30, 0.40, 0.50, 0.60], [0.70, 0.80, 0.90]):
    m = metrics(run_all("v3", dev, S, Tracer(), Faults(), Breaker(), {"thresholds": {"approve": ap, "decline": de}, "conf_min": min(.7, de)}))
    r = {"approve_t": ap, "decline_t": de, "expected_cost": m["expected_cost"], "accuracy": m["accuracy"], "fn_rate": m["fn_rate"], "fp_rate": m["fp_rate"], "esc_precision": m["escalation_precision"]}
    rows.append(r); print(r, flush=True)
best = min(rows, key=lambda r: (r["expected_cost"], r["fn_rate"], r["approve_t"])); print("BEST (lowest cost, ties -> lowest fn, then most conservative approve_t):", best)
json.dump({"grid": rows, "best": best}, open(os.path.join(os.path.dirname(__file__), "..", "results", "calibration_llm.json"), "w"), indent=1)
