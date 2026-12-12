"""Pure metric functions (unit-tested against hand calculations)."""
from __future__ import annotations
import math
from collections import defaultdict


def unique_docs(hits: list[dict], k: int = 5) -> list[str]:
    seen = []
    for h in hits[:k]:
        if h["doc_id"] not in seen: seen.append(h["doc_id"])
    return seen


def retrieval_scores(hits: list[dict], relevant: list[str], k: int = 5) -> dict:
    """Doc-level relevance judged on the top-k chunks. precision = share of the top-k chunks from a relevant doc;
    recall = share of relevant docs found (capped at k relevant docs); MRR = 1 / rank of the first relevant chunk."""
    rel = set(relevant); top = hits[:k]
    if not rel: return {}
    flags = [h["doc_id"] in rel for h in top]
    found = rel & set(unique_docs(top, k))
    return dict(precision=sum(flags) / k, recall=len(found) / min(len(rel), k),
                mrr=next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0), hit=float(any(flags)))


def percentile(xs: list[float], p: float) -> float:
    if not xs: return 0.0
    xs = sorted(xs); i = (len(xs) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def mean(xs): xs = [x for x in xs if x is not None]; return sum(xs) / len(xs) if xs else None


def summarise(rows: list[dict]) -> dict:
    """rows: one dict per golden item with keys category, should_abstain, abstained, retrieval{...}, pass_rate, hallucinated, latency_s, override."""
    ans = [r for r in rows if not r["should_abstain"]]
    una = [r for r in rows if r["should_abstain"]]
    gen = [r for r in ans if not r["abstained"] and r.get("pass_rate") is not None]
    judged = [r for r in ans if not r["abstained"] and r.get("hallucinated") is not None]
    out = dict(
        recall_at_5=mean([r["retrieval"].get("recall") for r in ans]),
        precision_at_5=mean([r["retrieval"].get("precision") for r in ans]),
        mrr=mean([r["retrieval"].get("mrr") for r in ans]),
        groundedness=mean([r["pass_rate"] for r in gen]),
        hallucination_rate=mean([float(r["hallucinated"]) for r in judged]),
        correct_abstention=mean([float(r["abstained"]) for r in una]),
        false_idk_rate=mean([float(r["abstained"]) for r in ans]),
        p95_end_to_end_s=percentile([r["latency_s"] for r in rows], 0.95),
        p50_end_to_end_s=percentile([r["latency_s"] for r in rows], 0.50),
        agent_override_rate=mean([float(r["override"]) for r in rows if r.get("override") is not None and not r["should_abstain"]]),
        answer_point_coverage=mean([r.get("points_covered") for r in gen]),
        cost_usd=sum(r.get("cost_usd", 0) for r in rows),
        n_items=len(rows),
    )
    by = defaultdict(list)
    for r in rows: by[r["category"]].append(r)
    out["by_category"] = {c: dict(n=len(v), recall=mean([x["retrieval"].get("recall") for x in v]), mrr=mean([x["retrieval"].get("mrr") for x in v]),
                                  abstained=mean([float(x["abstained"]) for x in v]), points=mean([x.get("points_covered") for x in v if not x["abstained"]]))
                          for c, v in by.items()}
    return out


def check_targets(summary: dict, targets: dict) -> list[dict]:
    rows = []
    for group in targets.values():
        for name, t in group.items():
            v = summary.get(name)
            if v is None: continue
            ok = v >= t["target"] if t["direction"] == "higher" else v <= t["target"]
            rows.append(dict(kpi=name, value=round(v, 4), target=t["target"], direction=t["direction"], met=bool(ok)))
    return rows
