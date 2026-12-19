"""KPI-gated deploy: run the dev split for candidate and active version; block + auto-rollback on regression."""
from . import registry
from .evaluation import run_all, compare, gate
from .tools import Faults, Breaker
from .observability import Tracer


def deploy_with_gate(candidate, systems, split="dev", log=print):
    active = registry.active(); alerts = [a for a in systems.alerts if a["split"] == split]
    rows_c = run_all(candidate, alerts, systems, Tracer(), Faults(), Breaker())
    rows_a = run_all(active, alerts, systems, Tracer(), Faults(), Breaker())
    ok, regs, c, b = compare(rows_c, rows_a)
    log(f"gate {candidate} vs active {active} on {split} (n={c['n']}): acc {b['accuracy']}->{c['accuracy']}  fn {b['fn_rate']}->{c['fn_rate']}  fp {b['fp_rate']}->{c['fp_rate']}")
    for r in regs: log(f"   REGRESSION: {r}")
    res = registry.deploy(candidate, gate_ok=ok); res["regressions"] = regs; res["metrics"] = c
    log("   ->", res["msg"]); return res
