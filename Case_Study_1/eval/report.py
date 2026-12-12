"""Assemble eval/results/report.md from the latest v1/v2 runs, the sweep, the embedding comparison and judge calibration."""
import json, yaml
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent; R = ROOT / "eval/results"
def latest(v):
    fs = sorted(R.glob(f"{v}_gpt-6-luna_*.json")); return json.load(open(fs[-1])) if fs else None
runs = {v: latest(v) for v in ("v1", "v2")}
tg = {k["kpi"]: k for k in (runs["v2"] or runs["v1"])["kpis"]}
L = ["# Evaluation report", "", f"Golden set: 40 items. Generator: `{(runs['v2'] or runs['v1'])['model']}` (cheap tier). Single runs of a reasoning model are noisy, so differences of a few points between runs are not meaningful.", "",
     "## KPIs against targets", "", "| KPI | target | v1 | v2 |", "|---|---|---|---|"]
for name, k in tg.items():
    cell = lambda v: "n/a" if runs[v] is None else next((f"{x['value']} {'OK' if x['met'] else 'MISS'}" for x in runs[v]["kpis"] if x["kpi"] == name), "n/a")
    L.append(f"| {name} | {'>=' if k['direction']=='higher' else '<='} {k['target']} | {cell('v1')} | {cell('v2')} |")
L += ["", "Bundle hashes: " + ", ".join(f"{v}={r['bundle_hash']}" for v, r in runs.items() if r), f"Access leaks on the golden set: " + ", ".join(f"{v}={r['access_leaks']}" for v, r in runs.items() if r), ""]
L += ["## By category (recall / MRR / abstained / answer-point coverage)", ""]
for v, r in runs.items():
    if r: L += [f"**{v}**", "", "| category | n | recall | MRR | abstained | points |", "|---|---|---|---|---|---|"] + [f"| {c} | {d['n']} | {d['recall'] and round(d['recall'],2)} | {d['mrr'] and round(d['mrr'],2)} | {d['abstained'] and round(d['abstained'],2)} | {d['points'] and round(d['points'],2)} |" for c, d in r["summary"]["by_category"].items()] + [""]
if (R / "sweep_best.yaml").exists():
    s = yaml.safe_load((R / "sweep_best.yaml").read_text()); L += ["## Hyperparameter sweep", "", s["note"], "", "![sweep](sweep.png)", ""]
if (R / "embeddings.csv").exists(): L += ["## Embedding comparison", "", pd.read_csv(R / "embeddings.csv").to_markdown(index=False), ""]
if (R / "judge_calibration.json").exists():
    j = json.load(open(R / "judge_calibration.json")); L += ["## Judge calibration", "", f"{j['n']} hand-labelled drafts: hallucination agreement {j['hallucination_agreement']:.0%}, override (approve vs not) agreement {j['override_agreement']:.0%}, 3-way action agreement {j['agent_action_agreement']:.0%}. Passed: {j['passed']}.", ""]
(R / "report.md").write_text("\n".join(L)); print("\n".join(L[:22]))
