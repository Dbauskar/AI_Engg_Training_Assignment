"""Reciprocal Rank Fusion: scale-agnostic, no weights to tune."""


def rrf(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """ranked_lists: lists of ids, best first. Returns {id: fused score}."""
    score: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, i in enumerate(lst, start=1):
            score[i] = score.get(i, 0.0) + 1.0 / (k + rank)
    return score
