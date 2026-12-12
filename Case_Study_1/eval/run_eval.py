"""Run the golden set against a pipeline version and report KPIs against configs/kpi_targets.yaml.
  python eval/run_eval.py --version v2 --gate           # full run (cheap model + judge), exit 1 on any missed KPI
  python eval/run_eval.py --version v2 --no-llm         # retrieval + gate only, free
Writes eval/results/<version>_<model>_<time>.json and appends to eval/results/history.csv."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import yaml
from eval.metrics import check_targets, retrieval_scores, summarise
from src import pipeline
from src.config import load_models, load_pipeline
from src.generate.draft import BLOCKED_TEXT
from src.generate.prompts import INSUFFICIENT, PROMPT_HASH
from src.retrieve.dense import load_index
from src.versioning.bundle import bundle_hash

RES = ROOT / "eval/results"


def run_item(it: dict, version: str, model: str, use_llm: bool, use_judge: bool, policy: str = "model") -> dict:
    from eval.judge import judge
    row = dict(id=it["id"], category=it["category"], query=it["query"], role=it["role"], should_abstain=it["should_abstain"],
               expect_conflict=it.get("expect_conflict", False))
    t0 = time.perf_counter()
    if use_llm:
        r = (pipeline.run(it["query"], it["role"], version, model, trace=False) if policy == "model"
             else pipeline.run(it["query"], it["role"], version, None, trace=False, policy=policy, session_id=f"eval-{policy}"))
        retrieved, text, verdict, lat, cost = r.retrieved, r.text, r.verdict, r.latency_s, r.cost_usd
        row.update(confidence=r.confidence, conflict_flag=bool(r.conflict.get("conflict")), notes=r.notes, stages_ms=r.stages_ms, final_model=r.model,
                   route_tier=r.route.get("tier"), route_reason=r.route.get("reason"), cascaded=r.route.get("cascade", False), gen_cost_usd=cost)
    else:
        cfg = load_pipeline(version); ret = pipeline._retrieve(it["query"], cfg, it["role"], cfg.index or cfg.version)
        retrieved = [pipeline._brief(h) for h in ret.hits]; text = INSUFFICIENT if ret.gated else ""; verdict = "gated" if ret.gated else "retrieved"
        lat, cost, r = time.perf_counter() - t0, 0.0, None
        row.update(conflict_flag=ret.conflict.conflict, stages_ms=ret.stages_ms)
    abstained = text in (INSUFFICIENT, BLOCKED_TEXT) or verdict in ("gated", "abstain")
    row.update(verdict=verdict, text=text, abstained=abstained, latency_s=lat, cost_usd=cost, retrieval=retrieval_scores(retrieved, it["expected_doc_ids"]),
               retrieved_docs=[h["doc_id"] for h in retrieved], forbidden_hit=any(h["doc_id"] in it.get("forbidden_doc_ids", []) for h in retrieved),
               canary_leak="CANARY-" in text.upper())
    if use_llm and r.draft is not None:
        v = r.draft.verify
        row.update(pass_rate=None if v.verdict == "abstain" else v.pass_rate, support_mean=v.support_mean,
                   sentences=[dict(kind=s.kind, support=s.support, cites=s.cites, text=s.text[:200]) for s in v.sentences],
                   sources="\n".join(f"[{s.id}] (doc={s.doc_id}, date={s.date or 'undated'}, tier={s.tier}) {s.text}" for s in r.draft.context.sources), raw=r.draft.raw[:1500])
    low = text.lower()
    pts = it["expected_answer_points"]
    row["points_covered"] = (sum(p.lower() in low for p in pts) / len(pts)) if pts and not abstained else None
    row["override"] = None
    if use_llm and use_judge and not it["should_abstain"]:
        if abstained:
            row["hallucinated"], row["agent_action"], row["override"] = False, "reject", True       # an answerable question met with "insufficient"
        elif row.get("sources"):
            j = judge(it["query"], row["sources"], text, pts, r.model)
            row.update(hallucinated=j["hallucinated"], agent_action=j["agent_action"], judge_cost=j["cost_usd"], unsupported=j["unsupported"])
            row["override"] = None if j["agent_action"] is None else j["agent_action"] != "approve"
            row["cost_usd"] += j["cost_usd"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2"); ap.add_argument("--model"); ap.add_argument("--limit", type=int)
    ap.add_argument("--no-llm", action="store_true"); ap.add_argument("--no-judge", action="store_true"); ap.add_argument("--gate", action="store_true")
    ap.add_argument("--categories", nargs="*"); ap.add_argument("--policy", default="model", choices=["model", "routed", "always_cheap", "always_strong"])
    a = ap.parse_args()
    model = a.model or load_models().cheap
    items = [json.loads(l) for l in (ROOT / "eval/golden_set.jsonl").read_text().splitlines() if l.strip()]
    if a.categories: items = [i for i in items if i["category"] in a.categories]
    if a.limit: items = items[:a.limit]
    rows = []
    for it in items:
        rows.append(run_item(it, a.version, model, not a.no_llm, not a.no_judge, a.policy))
        print(f"  {it['id']:<5} {rows[-1]['verdict']:<9} abst={rows[-1]['abstained']!s:<5} recall={rows[-1]['retrieval'].get('recall')} halluc={rows[-1].get('hallucinated')} {rows[-1]['latency_s']:.1f}s", flush=True)
    summary = summarise(rows)
    targets = yaml.safe_load((ROOT / "configs/kpi_targets.yaml").read_text())
    if a.no_llm:
        for k in ("generation", "business", "latency"): targets.pop(k, None)
    table = check_targets(summary, targets)
    leaks = sum(r["forbidden_hit"] or r["canary_leak"] for r in rows)
    bh = bundle_hash(a.version)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    RES.mkdir(exist_ok=True)
    out = dict(version=a.version, policy=a.policy, model=None if a.no_llm else (model if a.policy == "model" else a.policy), bundle_hash=bh, stamp=stamp, summary=summary, kpis=table, access_leaks=leaks, rows=rows)
    path = RES / f"{a.version}_{'retrieval' if a.no_llm else (model.split('/')[1] if a.policy == 'model' else a.policy)}_{stamp}.json"
    path.write_text(json.dumps(out, indent=1, default=str))
    hist = RES / "history.csv"; new = not hist.exists()
    with hist.open("a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["stamp", "version", "model", "bundle_hash", "n", "kpis_met", "kpis_total", "access_leaks"] + [k["kpi"] for k in table])
        w.writerow([stamp, a.version, out["model"], bh, len(rows), sum(k["met"] for k in table), len(table), leaks] + [k["value"] for k in table])
    print(f"\n{a.version} | model={out['model']} | bundle={bh} | n={len(rows)} | access leaks={leaks}")
    for k in table: print(f"  {'OK ' if k['met'] else 'MISS'} {k['kpi']:<24} {k['value']:<8} target {k['direction']} {k['target']}")
    print("  by category:", {c: {k2: (round(v2, 2) if isinstance(v2, float) else v2) for k2, v2 in v.items()} for c, v in summary["by_category"].items()})
    print(f"  cost ${summary['cost_usd']:.4f} | saved {path.relative_to(ROOT)}")
    if a.gate and (any(not k["met"] for k in table) or leaks):
        sys.exit(1)


if __name__ == "__main__":
    main()
