"""Confidence band (High / Medium / Low) from retrieval strength, the margin over the next distinct document, and
(after generation) the verifier pass rate. Weights are starting values, tuned with the golden set."""
from __future__ import annotations

W_TOP, W_MARGIN, W_PASS = 0.5, 0.2, 0.3
HIGH, MEDIUM = 0.75, 0.5


def confidence(top_sim: float, margin: float, pass_rate: float | None = None, conflict: bool = False) -> tuple[str, float]:
    top = min(max((top_sim - 0.4) / 0.4, 0.0), 1.0)          # 0.4 -> 0, 0.8 -> 1 (bge cosine range seen in the corpus)
    mar = min(max(margin / 0.1, 0.0), 1.0)
    if pass_rate is None:
        score = (W_TOP * top + W_MARGIN * mar) / (W_TOP + W_MARGIN)
    else:
        score = W_TOP * top + W_MARGIN * mar + W_PASS * pass_rate
    if conflict:
        score = min(score, MEDIUM + 0.2 * (HIGH - MEDIUM))    # a conflict can never be High
    band = "High" if score >= HIGH else "Medium" if score >= MEDIUM else "Low"
    return band, round(score, 3)


def margin_over_next_doc(hits: list[dict]) -> float:
    """Dense-similarity gap between the best hit and the best hit from a different document."""
    if not hits:
        return 0.0
    first = hits[0]
    other = next((h for h in hits[1:] if h["doc_id"] != first["doc_id"]), None)
    return round(first["score"] - (other["score"] if other else 0.0), 4)
