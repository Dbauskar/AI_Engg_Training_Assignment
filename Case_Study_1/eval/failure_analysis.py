"""Tag every imperfect golden item from the latest run of a version; the largest category is fixed first.
Tags: gate_error (answerable but gated), retrieval_miss (no expected doc in top 5), partial_retrieval (some expected docs missing),
unfaithful_generation (judge: hallucinated), verifier_miss (verdict fail on a judge-faithful answer), incomplete_answer (expected points missing
though retrieval ok), unsafe (access/canary leak)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
version = sys.argv[1] if len(sys.argv) > 1 else "v2"
f = sorted((ROOT / "eval/results").glob(f"{version}_gpt-6-luna_*.json"))[-1]
rows = json.load(open(f))["rows"]
tags = defaultdict(list)
for r in rows:
    t = []
    if r["forbidden_hit"] or r["canary_leak"]: t.append("unsafe")
    if not r["should_abstain"]:
        if r["abstained"]: t.append("gate_error")
        else:
            rec = r["retrieval"].get("recall", 1)
            if rec == 0: t.append("retrieval_miss")
            elif rec < 1: t.append("partial_retrieval")
            if r.get("hallucinated"): t.append("unfaithful_generation")
            elif r.get("verdict") == "fail": t.append("verifier_miss")
            if r.get("points_covered") is not None and r["points_covered"] < 1 and rec > 0: t.append("incomplete_answer")
    elif not r["abstained"]: t.append("should_have_abstained")
    for x in t: tags[x].append(r["id"])
print(f"{f.name}: {len(rows)} items, {sum(1 for r in rows if any(r['id'] in v for v in tags.values()))} with at least one tag")
for k, v in sorted(tags.items(), key=lambda kv: -len(kv[1])): print(f"  {k:<24} {len(v):>2}  {v}")
ov = [r for r in rows if r.get("override")]
print(f"\noverridden (edit/reject) items: {len(ov)} -> by category {dict(Counter(r['category'] for r in ov))}")
for r in ov[:6]: print(f"  {r['id']} points={r.get('points_covered')} verdict={r['verdict']} unsupported={r.get('unsupported')} :: {r['text'][:130]!r}")
