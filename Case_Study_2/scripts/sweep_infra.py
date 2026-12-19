"""Evidence for the infrastructure hyperparameters (simulated models, DEV split only): max_steps, conf_min, tool timeout x retries.
Writes results/sweep_infra.md"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fraudcopilot import tools, loops
from fraudcopilot.tools import Systems, Faults, Breaker
from fraudcopilot.observability import Tracer
from fraudcopilot.evaluation import run_all, metrics
loops.REGRESSION_LOG = "/tmp/sweep_reg.jsonl"
S = Systems(); dev = [a for a in S.alerts if a["split"] == "dev"]; md = ["# Infrastructure hyperparameter sweeps (dev split, simulated models)\n"]
md += ["## max_steps (v4)", "| max_steps | accuracy | fallback runs | avg tool calls |", "|---|---|---|---|"]
for ms in (4, 5, 6, 7, 8, 10):
    m = metrics(run_all("v4", dev, S, Tracer(), Faults(), Breaker(), {"max_steps": ms})); md.append(f"| {ms} | {m['accuracy']} | {m['degraded']} | {m['avg_tool_calls']} |")
md += ["\n## conf_min (v4; costs: missed fraud 10, needless escalation 0.3-0.5)", "| conf_min | accuracy | fn_rate | escalation_rate | expected_cost |", "|---|---|---|---|---|"]
for cm in (0.5, 0.6, 0.7, 0.8, 0.9):
    m = metrics(run_all("v4", dev, S, Tracer(), Faults(), Breaker(), {"conf_min": cm})); md.append(f"| {cm} | {m['accuracy']} | {m['fn_rate']} | {m['escalation_rate']} | {m['expected_cost']} |")
md += ["\n## tool timeout x retries under a TRANSIENT fault (merchant-risk tool fails its first attempt on every alert; v4)", "| timeout ms | retries | degraded runs | mean time s | p95 s |", "|---|---|---|---|---|"]
for to in (500, 2000, 5000):
    for rt in (0, 1, 2):
        tools.TOOL_TIMEOUT_MS, tools.TOOL_RETRIES = to, rt; f = Faults(); f.set("get_merchant_risk", "flaky")
        m = metrics(run_all("v4", dev, S, Tracer(), f, Breaker())); md.append(f"| {to} | {rt} | {m['degraded']}/{m['n']} | {m['mean_time_s']} | {m['p95_time_s']} |")
tools.TOOL_TIMEOUT_MS, tools.TOOL_RETRIES = 2000, 1
open(os.path.join(os.path.dirname(__file__), "..", "results", "sweep_infra.md"), "w").write("\n".join(md)); print("\n".join(md))
