"""BM25 keyword retrieval. Tokens keep hyphenated codes whole (E-4886, NX-200) so exact codes match exactly."""
from __future__ import annotations
import re
from functools import lru_cache
from rank_bm25 import BM25Okapi
from .dense import ROLE_TIERS, load_index

TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
STOP = frozenset("a an and are as at be but by can do does for from had has have he her his how i if in is it its just me my no "
                 "not of on or our she so that the their them then there these they this to up was we were what when where "
                 "which who why will with you your hi hello thanks thank please keep keeps get gets got been being would could should".split())


def tokenize(text: str) -> list[str]:
    """Lower-case tokens, hyphenated codes kept whole, stopwords dropped (they made BM25 match noise on long queries)."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


@lru_cache(maxsize=8)
def _index(index: str, role: str):
    chunks, _, _ = load_index(index)
    allowed = [c for c in chunks.values() if c["access_tier"] in ROLE_TIERS[role]]    # access filter BEFORE scoring
    return allowed, BM25Okapi([tokenize(c["embed_text"]) for c in allowed])


def bm25_search(query: str, index: str, role: str, k: int = 20) -> list[dict]:
    allowed, bm = _index(index, role)
    scores = bm.get_scores(tokenize(query))
    order = sorted(range(len(allowed)), key=lambda i: -scores[i])[:k]
    return [dict(allowed[i], bm25=round(float(scores[i]), 3)) for i in order if scores[i] > 0]
