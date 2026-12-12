"""Context assembler: turns ranked chunks into a token-budgeted, wrapped source block."""
from __future__ import annotations
import re
from dataclasses import dataclass
from html import escape
from typing import Callable

Count = Callable[[str], int]
WRAP_OVERHEAD = 30            # approximate tokens used by the <source ...> tag itself


@dataclass
class Source:
    id: str                    # S1, S2, ...
    chunk_id: str
    doc_id: str
    product: str
    date: str
    tier: str
    section: str
    text: str
    tokens: int
    truncated: bool = False


@dataclass
class Context:
    sources: list[Source]
    rendered: str
    tokens_used: int
    dropped_chunk_ids: list[str]


def _truncate(text: str, max_tokens: int, count: Count) -> tuple[str, bool]:
    if count(text) <= max_tokens:
        return text, False
    words = text.split()
    lo, hi = 1, len(words)
    while lo < hi:                                   # largest prefix that fits
        mid = (lo + hi + 1) // 2
        if count(" ".join(words[:mid])) <= max_tokens: lo = mid
        else: hi = mid - 1
    return " ".join(words[:lo]), True


def _safe(text: str) -> str:
    """Stop a source from closing its own wrapper tag or opening a fake one."""
    return re.sub(r"</?\s*(source|ticket)\b[^>]*>", "[tag removed]", text, flags=re.I)


def _attr(v: str) -> str:
    return escape(v or "unknown", quote=True)


def assemble(chunks: list[dict], count: Count, budget: int = 3000, top1_share: float = 0.4,
             use_clean_text: bool = True) -> Context:
    """`chunks` are ranked best-first. The top-1 source is guaranteed up to `top1_share` of the budget; the remaining
    sources fill what is left in rank order. Sources that do not fit are dropped (and listed), never silently cut mid-way
    unless they are the top-1 or the last one that partly fits."""
    sources, dropped, used = [], [], 0
    reserve = int(budget * top1_share)
    for rank, c in enumerate(chunks):
        text = _safe(c["clean_text"] if use_clean_text and c.get("clean_text") else c["text"])
        if rank == 0:
            text, trunc = _truncate(text, budget - WRAP_OVERHEAD, count)
            cost = count(text) + WRAP_OVERHEAD
            held_back = max(0, min(reserve, cost))      # tokens reserved for top-1 (already spent by it)
        else:
            room = budget - used
            if room <= WRAP_OVERHEAD + 20:
                dropped.append(c["chunk_id"]); continue
            text, trunc = _truncate(text, room - WRAP_OVERHEAD, count)
            cost = count(text) + WRAP_OVERHEAD
        used += cost
        sources.append(Source(f"S{len(sources)+1}", c["chunk_id"], c["doc_id"], c.get("product", ""), c.get("date", ""),
                              c.get("access_tier", "public"), c.get("section", ""), text, cost, trunc))
    rendered = "\n".join(
        f'<source id="{s.id}" doc="{_attr(s.doc_id)}" product="{_attr(s.product)}" date="{_attr(s.date or "undated")}" '
        f'tier="{_attr(s.tier)}" section="{_attr(s.section)}">\n{s.text}\n</source>' for s in sources)
    return Context(sources, rendered, used, dropped)
