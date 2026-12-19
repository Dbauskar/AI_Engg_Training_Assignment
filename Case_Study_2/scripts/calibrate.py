"""Calibrate hyperparameters on the DEV split only (test split is never used for tuning)."""
import json, itertools, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fraudcopilot.tools import Systems, Faults, Breaker
from fraudcopilot.observability import Tracer
from fraudcopilot.evaluation import run_all, metrics

S = Systems(); dev = [a for a in S.alerts if a["split"] == "dev"]
def ev(version, ov): return metrics(run_all(version, dev, S, Tracer(), Faults(), Breaker(), ov))
out = {"threshold_grid": [], "temperature_sweep": [], "conf_min_note": "conf_min fixed at 0.70 (>= decline_t); not independently tuned"}
print("== threshold grid (v3 pipeline, dev split; objective = expected cost, FN weighted 10x) ==")
for a, d in itertools.product([0.10, 0.15, 0.20, 0.25, 0.30, 0.40], [0.60, 0.70, 0.80, 0.90]):
    m = ev("v3", {"thresholds": {"approve": a, "decline": d}, "conf_min": min(.7, d)})
    out["threshold_grid"].append({"approve_t": a, "decline_t": d, "expected_cost": m["expected_cost"], "accuracy": m["accuracy"], "fn_rate": m["fn_rate"], "fp_rate": m["fp_rate"], "esc_precision": m["escalation_precision"]})
    print(f"approve_t={a:.2f} decline_t={d:.2f} cost={m['expected_cost']:.3f} acc={m['accuracy']:.3f} fn={m['fn_rate']:.3f} fp={m['fp_rate']:.3f} escP={m['escalation_precision']:.3f}")
best = min(out["threshold_grid"], key=lambda r: (r["expected_cost"], r["fn_rate"]))
out["best_thresholds"] = best; print("BEST:", best)
print("== reasoning temperature sweep (v3 pipeline) ==")
for t in [0.0, 0.2, 0.5, 0.7, 1.0]:
    m = ev("v3", {"temp_reason": t}); out["temperature_sweep"].append({"temp": t, "accuracy": m["accuracy"], "fn_rate": m["fn_rate"], "expected_cost": m["expected_cost"]})
    print(f"temp={t}: acc={m['accuracy']} fn={m['fn_rate']} cost={m['expected_cost']}")
print("== context-budget sweep (v4, dev): what gets dropped as the budget shrinks ==")
from fraudcopilot import context as C
from fraudcopilot.agent import investigate
out["context_budget_sweep"] = []
runs = [investigate(a, "v4", S, Tracer(), Faults(), Breaker()) for a in dev]
for bud in (300, 600, 900, 1500, 3000):
    infos = [C.assemble({}, r["_outputs"], bud)[1] for r in runs]
    live_hit = sum(any(d in ("get_transaction_history", "get_merchant_risk", "get_customer_profile") for d in i["dropped"]) for i in infos)
    row = {"budget_chars": bud, "runs_dropping_any_section": sum(bool(i["dropped"]) for i in infos), "runs_dropping_LIVE_tool_output": live_hit, "avg_chars_used": round(sum(i["chars"] for i in infos) / len(infos))}
    out["context_budget_sweep"].append(row); print(row)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "calibration.json"), "w"), indent=1)
