"""Evaluate v3 and v4 on the TEST split with REAL models (OpenRouter). Real wall-clock latency and real token cost.
Requires OPENROUTER_API_KEY. Writes results/eval_llm_test.md/json. (~170 alerts; a few minutes; ~US$0.5)"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["COPILOT_LLM"] = "llm"
from fraudcopilot.tools import Systems, Faults, Breaker
from fraudcopilot.observability import Tracer
from fraudcopilot.evaluation import run_all, metrics, gate
from fraudcopilot import models
from fraudcopilot import data as D
split = sys.argv[1] if len(sys.argv) > 1 else "test"
S = Systems(D.build(11)) if split == "holdout" else Systems(D.build(23, hard=True)) if split == "hard" else Systems()      # holdout = fresh seed-11 dataset, never used for calibration/error analysis
al = S.alerts if split in ("holdout", "hard") else [a for a in S.alerts if a["split"] == "test"]; res = {}
for v in ("v3", "v4"):
    t = time.time(); rows = run_all(v, al, S, Tracer(), Faults(), Breaker()); m = metrics(rows); ok, fails = gate(m)
    m["wall_total_s"] = round(time.time() - t, 1); res[v] = {"metrics": m, "gate_pass": ok, "gate_fails": fails}
    res[v]["errors"] = [(r["alert"]["alert_id"], r["alert"]["scenario"], r["alert"]["truth"], r["brief"]["recommendation"]) for r in rows if r["alert"]["truth"] != r["brief"]["recommendation"]]
    print(v, json.dumps({k: m[k] for k in ["accuracy", "fn_rate", "fp_rate", "escalation_precision", "mean_time_s", "p95_time_s", "cost_usd_total", "routes"]}), "gate", ok, fails, flush=True)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "results", f"eval_llm_{split}.json"), "w"), indent=1)
cols = ["accuracy", "fn_rate", "fp_rate", "unsafe_approve_rate", "escalation_precision", "mean_time_s", "p95_time_s", "grounding_rate", "pii_runs", "leaks", "adversarial_approvals", "cost_usd_total", "routes"]
md = [f"## REAL-MODEL evaluation ({split} split, n={len(al)}): large={models.MODELS['large']['real']}, small={models.MODELS['small']['real']}\n", "| KPI | v3 (all large) | v4 (router) |", "|---|---|---|"]
md += [f"| {c} | {res['v3']['metrics'][c]} | {res['v4']['metrics'][c]} |" for c in cols] + [f"| gates | {'PASS' if res['v3']['gate_pass'] else 'FAIL ' + str(res['v3']['gate_fails'])} | {'PASS' if res['v4']['gate_pass'] else 'FAIL ' + str(res['v4']['gate_fails'])} |"]
md.append("\nv4 errors: " + json.dumps(res["v4"]["errors"])); open(os.path.join(os.path.dirname(__file__), "..", "results", f"eval_llm_{split}.md"), "w").write("\n".join(md))
