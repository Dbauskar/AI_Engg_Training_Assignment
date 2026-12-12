"""Calibrate the verifier's lexical support threshold against judge labels, using stored eval runs (no new API calls).
For each threshold t: recompute each answer's pass_rate (share of claim sentences that are cited, valid and support >= t).
Reports groundedness among judge-faithful answers and how many judge-hallucinated answers would still verify (verdict pass)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
files = sorted((ROOT / "eval/results").glob("v*_gpt-6-luna_*.json")) if len(sys.argv) < 2 else [Path(p) for p in sys.argv[1:]]
latest = {}
for f in files: latest[json.load(open(f))["version"]] = f       # newest run per version
sys.path.insert(0, str(ROOT))
from src.generate.verifier import NOTICE
rows = []
for f in latest.values():
    for r in json.load(open(f))["rows"]:
        if r.get("sentences") and r.get("hallucinated") is not None and not r["abstained"]: rows.append(r)
def pass_rate(r, t):
    claims = [s for s in r["sentences"] if s["kind"] not in ("framing", "notice") and not NOTICE.search(s["text"])]
    ok = [s for s in claims if s["kind"] in ("supported", "weak") and s["support"] >= t]
    return len(ok) / len(claims) if claims else 0
print(f"{len(rows)} answered items from {[f.name for f in latest.values()]}; judge-hallucinated: {sum(r['hallucinated'] for r in rows)}")
print(f"{'t':>5} {'groundedness(faithful)':>24} {'faithful verified':>18} {'halluc still verified':>22}")
best = None
for t in [0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]:
    f = [pass_rate(r, t) for r in rows if not r["hallucinated"]]; h = [pass_rate(r, t) for r in rows if r["hallucinated"]]
    g = sum(f) / len(f); fv = sum(x >= 0.8 for x in f) / len(f); hv = sum(x >= 0.8 for x in h)
    print(f"{t:>5} {g:>24.3f} {fv:>18.3f} {hv:>10}/{len(h)}")
    if hv == 0 and (best is None or g > best[1]): best = (t, g)
print("recommended threshold (max groundedness with no judge-hallucinated answer verified):", best)
weak = [(s["support"], s["text"]) for r in rows if not r["hallucinated"] for s in r["sentences"] if s["kind"] == "weak"]
print(f"\n{len(weak)} 'weak' sentences in judge-faithful answers (lexical false alarms), lowest supports:")
for sup, t in sorted(weak)[:6]: print(f"  {sup:.2f}  {t[:110]}")
