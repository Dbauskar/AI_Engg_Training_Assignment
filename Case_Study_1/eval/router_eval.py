"""Router evaluation: always-cheap vs always-strong vs routed over the golden set (version v2 by default).
  python eval/router_eval.py              # runs the three policies in parallel (calls the models + judge), then reports
  python eval/router_eval.py --report     # only recombine the latest per-policy runs
Quality = share of answerable items the simulated agent approves as is (1 - override rate). Target: routed >= 95% of always-strong quality
at <= 40% of its generator cost. Cost counts generator calls only (judge excluded), including cascade attempts."""
import argparse, glob, json, subprocess, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "eval/results"; POLICIES = ["always_cheap", "always_strong", "routed"]


def load(policy, version):
    fs = sorted(glob.glob(str(RES / f"{version}_{policy}_*.json")))
    return json.load(open(fs[-1])) if fs else None


def quality(rows):
    ans = [r for r in rows if not r["should_abstain"]]
    return 1 - sum(bool(r.get("override")) for r in ans) / len(ans)


def report(version):
    runs = {p: load(p, version) for p in POLICIES}
    if not all(runs.values()): sys.exit(f"missing runs: {[p for p, r in runs.items() if not r]}")
    out = {}
    for p, r in runs.items():
        s, rows = r["summary"], r["rows"]
        out[p] = dict(quality=quality(rows), groundedness=s["groundedness"], hallucination=s["hallucination_rate"], override=s["agent_override_rate"],
                      p95_s=s["p95_end_to_end_s"], gen_cost=sum(x.get("gen_cost_usd", 0) for x in rows), false_idk=s["false_idk_rate"],
                      route_mix=dict(Counter(x.get("route_tier") for x in rows if x["verdict"] not in ("gated",))), escalated=sum(bool(x.get("cascaded")) for x in rows),
                      points=s["answer_point_coverage"])
    st, rt, ch = out["always_strong"], out["routed"], out["always_cheap"]
    out["target"] = dict(quality_ratio=rt["quality"] / st["quality"] if st["quality"] else None, cost_ratio=rt["gen_cost"] / st["gen_cost"] if st["gen_cost"] else None)
    out["target"]["met"] = bool(out["target"]["quality_ratio"] >= 0.95 and out["target"]["cost_ratio"] <= 0.40)
    # misroute analysis
    R = {p: {x["id"]: x for x in runs[p]["rows"]} for p in POLICIES}
    under = [i for i, x in R["routed"].items() if not x["should_abstain"] and x.get("override") and not R["always_strong"][i].get("override")]
    over = [i for i, x in R["routed"].items() if x.get("route_tier") == "strong" and not x["should_abstain"] and not R["always_cheap"][i].get("override") and x["verdict"] != "gated"]
    out["misroutes"] = dict(under_routed=[dict(id=i, category=R["routed"][i]["category"], tier=R["routed"][i].get("route_tier"), reason=R["routed"][i].get("route_reason"),
                                               features=None) for i in under],
                            over_routed=[dict(id=i, category=R["routed"][i]["category"], reason=R["routed"][i].get("route_reason")) for i in over])
    (RES / f"router_{version}.json").write_text(json.dumps(out, indent=1))
    print(f"{'policy':<14}{'quality':>8}{'ground.':>9}{'halluc.':>9}{'override':>9}{'P95 s':>7}{'gen cost $':>12}{'escal.':>7}  route mix")
    for p in POLICIES:
        o = out[p]; print(f"{p:<14}{o['quality']:>8.3f}{o['groundedness'] or 0:>9.3f}{o['hallucination'] or 0:>9.3f}{o['override'] or 0:>9.3f}{o['p95_s']:>7.1f}{o['gen_cost']:>12.5f}{o['escalated']:>7}  {o['route_mix']}")
    t = out["target"]; print(f"\nrouted vs always-strong: quality {t['quality_ratio']:.1%} (target >=95%), cost {t['cost_ratio']:.1%} (target <=40%) -> target met: {t['met']}")
    print("under-routed (routed overridden, strong was fine):", [(m['id'], m['category'], m['reason']) for m in out["misroutes"]["under_routed"]])
    print("over-routed (strong used, cheap was fine):", [(m['id'], m['reason']) for m in out["misroutes"]["over_routed"]])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for p, c in zip(POLICIES, ["#2a9d8f", "#264653", "#e76f51"]):
        ax.scatter(out[p]["gen_cost"], out[p]["quality"], s=120, color=c, label=p, zorder=3)
        ax.annotate(p, (out[p]["gen_cost"], out[p]["quality"]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set(xlabel="generator cost over the golden set (USD)", ylabel="quality (agent approval rate)", title="Router: cost vs quality"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(RES / "router_cost_quality.png", dpi=130)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", default="v2"); ap.add_argument("--report", action="store_true"); a = ap.parse_args()
    if not a.report:
        procs = [subprocess.Popen([sys.executable, str(ROOT / "eval/run_eval.py"), "--version", a.version, "--policy", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for p in POLICIES]
        for pr in procs: pr.wait()
    report(a.version)


if __name__ == "__main__":
    main()
