"""Metadata-based conflict and staleness detection over the retrieved sources (no LLM)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field


@dataclass
class ConflictInfo:
    conflict: bool = False
    reasons: list[str] = field(default_factory=list)
    newer_doc: str = ""
    older_docs: list[str] = field(default_factory=list)
    undated_docs: list[str] = field(default_factory=list)

    def as_dict(self):
        return self.__dict__.copy()


def _family(doc_id: str) -> str:
    return re.sub(r"_v\d+(\.\d+)*$", "", doc_id)


def _vkey(v: str):
    return tuple(int(x) for x in re.findall(r"\d+", v or "0"))


def detect(hits: list[dict]) -> ConflictInfo:
    info = ConflictInfo()
    docs = {h["doc_id"]: h for h in hits}
    # 1. an explicit `supersedes` link where both documents were retrieved
    for d, h in docs.items():
        if h.get("supersedes") and h["supersedes"] in docs:
            info.conflict = True; info.newer_doc = d; info.older_docs.append(h["supersedes"])
            info.reasons.append(f"{d} supersedes {h['supersedes']}")
    # 2. same document family retrieved in different versions
    fams: dict[str, list[dict]] = {}
    for h in docs.values():
        if h["source_type"] == "manual":
            fams.setdefault(_family(h["doc_id"]), []).append(h)
    for fam, hs in fams.items():
        if len({h["version"] for h in hs}) > 1:
            hs = sorted(hs, key=lambda h: _vkey(h["version"]))
            info.conflict = True; info.newer_doc = info.newer_doc or hs[-1]["doc_id"]
            info.older_docs += [h["doc_id"] for h in hs[:-1] if h["doc_id"] not in info.older_docs]
            info.reasons.append(f"{fam}: versions {', '.join(h['version'] for h in hs)} both retrieved")
    # 3. undated sources next to a dated source for the same product are unreliable (cannot be ordered)
    info.undated_docs = sorted({h["doc_id"] for h in hits if not h["date"] and h["source_type"] != "ticket"})
    if info.undated_docs and any(h["date"] and h["source_type"] != "ticket" and h["product"] in {u["product"] for u in hits if u["doc_id"] in info.undated_docs} for h in hits):
        info.conflict = True; info.reasons.append("undated source retrieved alongside dated sources: " + ", ".join(info.undated_docs))
    # 4. different dated manuals/wiki for the same product disagree only if older docs overlap: handled by 1-2
    return info
