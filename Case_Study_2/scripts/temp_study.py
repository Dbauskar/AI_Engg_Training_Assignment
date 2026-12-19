"""Evidence for the write-up temperature (LLM mode): does a higher temperature make the brief-writer invent numbers?
Uses the small model on verified claims from 12 v4 briefs; measures numeric-fidelity violations. Writes results/temp_study.md"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["COPILOT_LLM"] = "llm"
from fraudcopilot.tools import Systems, Faults, Breaker
from fraudcopilot.observability import Tracer
from fraudcopilot.agent import investigate
from fraudcopilot import models
S = Systems(); al = [a for a in S.alerts if a["split"] == "test" and not a["adversarial"]][::7][:12]
briefs = [investigate(a, "v4", S, Tracer(), Faults(), Breaker(), {"temp_write": 99}) for a in al]   # 99 -> summary step skipped below
rows = []
for t in (0.0, 0.2, 0.7, 1.0):
    bad = n = 0
    for b in briefs:
        ct = "\n".join(c["text"] for c in b["claims"] if c["source"] in ("tool", "note", "policy", "guard"))
        try: sm = models.write_summary(ct, b["recommendation"], t)
        except Exception: continue
        n += 1; bad += not models.numbers_faithful(sm, ct + f" {b['recommendation']} {b['confidence']}")
    rows.append((t, n, bad))
md = ["# Write-up temperature study (small model, 12 briefs)\n", "| temp_write | summaries | with invented numbers | rate |", "|---|---|---|---|"] + [f"| {t} | {n} | {b} | {b / max(1, n):.0%} |" for t, n, b in rows]
open(os.path.join(os.path.dirname(__file__), "..", "results", "temp_study.md"), "w").write("\n".join(md)); print("\n".join(md))
