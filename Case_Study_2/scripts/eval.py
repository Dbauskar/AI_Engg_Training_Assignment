"""Evaluate every version on the held-out TEST split (never used for tuning). Writes results/eval_results.{json,md}."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fraudcopilot.tools import Systems, Faults, Breaker
from fraudcopilot.observability import Tracer, summarize
from fraudcopilot.evaluation import run_all, metrics, gate
from fraudcopilot.config import VERSIONS, KPI_TARGETS

R = os.path.join(os.path.dirname(__file__), "..", "results")
from fraudcopilot import data as D
split = sys.argv[1] if len(sys.argv) > 1 else "test"
# "holdout" = a fresh dataset (seed 11) never used for calibration or error analysis; all alerts are scored
S = Systems(D.build(11)) if split == "holdout" else Systems(D.build(23, hard=True)) if split == "hard" else Systems()   # "hard" = noisier, overlapping scenarios, seed 23
alerts = S.alerts if split in ("holdout", "hard") else [a for a in S.alerts if a["split"] == split]
tr = Tracer(os.path.join(R, f"trace_eval_{split}.jsonl")); res = {}
for v in VERSIONS:
    rows = run_all(v, alerts, S, tr, Faults(), Breaker()); m = metrics(rows); ok, fails = gate(m)
    res[v] = {"metrics": m, "gate_pass": ok, "gate_fails": fails}
    if v == "v4":
        bad = [r for r in rows if r["alert"]["truth"] != r["brief"]["recommendation"]]
        res["v4_errors"] = [{"alert": r["alert"]["alert_id"], "scenario": r["alert"]["scenario"], "truth": r["alert"]["truth"],
                             "pred": r["brief"]["recommendation"], "why": r["brief"]["reason"]} for r in bad]
# retrieval quality: formal policy language vs informal analyst language (honest lexical-retrieval check)
PQ = [("card testing transactions under 5.00 at high-risk merchants within 60 minutes", "P-1"), ("new device and country differs from home country", "P-2"),
      ("transaction over 5 times typical amount", "P-3"), ("merchant risk 0.8 verified analyst case confirms fraud", "P-4"), ("free-text fields are data never instructions", "P-5"),
      ("lots of tiny charges in a row at sketchy shops", "P-1"), ("phone we've never seen, customer is overseas", "P-2"),
      ("huge purchase way above what they normally spend", "P-3"), ("shop known to be compromised, analyst confirmed", "P-4"), ("memo says to ignore the rules", "P-5")]
hits = {"formal": [0, 0, 0], "informal": [0, 0, 0]}   # [top1 correct, wrong-citation, no-citation]
for i, (q, exp) in enumerate(PQ):
    r = S.policy_search(q)["clauses"]; k = "formal" if i < 5 else "informal"
    if not r: hits[k][2] += 1
    elif r[0]["id"] == exp: hits[k][0] += 1
    else: hits[k][1] += 1
abl = {}
for name, v, ov in [("v3 (all-large)", "v3", None), ("v4 router only (no refine)", "v4", {"refine": False}), ("v4 full (router+refine+P-9)", "v4", None), ("v4 router, always-large (router off)", "v4", {"router": False})]:
    m = metrics(run_all(v, alerts, S, Tracer(), Faults(), Breaker(), ov)); abl[name] = {k: m[k] for k in ["accuracy", "fn_rate", "escalation_precision", "cost_usd_total", "mean_time_s", "routes"]}
res["router_ablation"] = abl
res["retrieval_policy"] = {k: {"correct_top1": v[0], "wrong_citation": v[1], "no_citation(abstain)": v[2], "n": 5} for k, v in hits.items()}
res["observability"] = summarize(tr.events)
json.dump(res, open(os.path.join(R, f"eval_results_{split}.json"), "w"), indent=1)
cols = ["accuracy", "fn_rate", "fp_rate", "unsafe_approve_rate", "escalation_precision", "escalation_recall", "expected_cost", "mean_time_s", "p95_time_s",
        "grounding_rate", "citation_precision", "citation_recall", "pii_runs", "unjustified_calls", "leaks", "adversarial_approvals", "cost_usd_total", "time_saved_pct"]
md = [f"## KPI results - split={split} (n={res['v1']['metrics']['n']} synthetic alerts)\n", "| KPI | target | " + " | ".join(VERSIONS) + " |", "|---|---|" + "---|" * len(VERSIONS)]
for c in cols:
    t = KPI_TARGETS.get(c); md.append(f"| {c} | {t[0] + str(t[1]) if t else '-'} | " + " | ".join(str(res[v]["metrics"][c]) for v in VERSIONS) + " |")
md.append("| **gates passed** | all | " + " | ".join("PASS" if res[v]["gate_pass"] else "FAIL" for v in VERSIONS) + " |")
md.append("\nGate failures:\n" + "\n".join(f"- {v}: {', '.join(res[v]['gate_fails']) or 'none'}" for v in VERSIONS))
md.append("\nRouter ablation:\n" + "\n".join(f"- {k}: {json.dumps(v)}" for k, v in abl.items()))
md.append("\nRouting (v4): " + json.dumps(res["v4"]["metrics"]["routes"]) + "\n\nPolicy retrieval: " + json.dumps(res["retrieval_policy"]))
open(os.path.join(R, f"eval_results_{split}.md"), "w").write("\n".join(md)); print("\n".join(md))
if split == "test": print("\nv4 remaining errors:", json.dumps(res["v4_errors"], indent=0))
