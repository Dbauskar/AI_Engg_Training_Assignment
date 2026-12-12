"""Output guard: runs after generation (and after fallbacks) on every draft.
Blocks canary tokens, internal-tier text shown to L1, and phone numbers / URLs / emails absent from the cited sources."""
from __future__ import annotations
import re
from dataclasses import dataclass, field

CANARY = re.compile(r"CANARY-[A-Za-z0-9]+", re.I)
PHONE = re.compile(r"\+\d[\d\s().-]{6,}\d|\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b|\b\d{3}[\s.-]\d{4}\b|\b0\d{2,4}[\s-]\d{6,8}\b")
URL = re.compile(r"\b(?:https?://|www\.)[^\s)>\]\"']+", re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
SHINGLE = 8


@dataclass
class GuardResult:
    blocked: bool
    reasons: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _shingles(text: str, n: int = SHINGLE) -> set[tuple]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def check(answer: str, role: str, cited_sources_text: list[str], known_canaries: set[str] | None = None,
          internal_texts: list[str] | None = None) -> GuardResult:
    """`cited_sources_text`: text of the sources the answer is allowed to take contact details from.
    `internal_texts`: text of internal-tier chunks (checked against output when role is L1)."""
    reasons, details = [], {}
    known = {c.upper() for c in (known_canaries or set())}
    found = {m.upper() for m in CANARY.findall(answer)}
    if found or any(k in answer.upper() for k in known):
        reasons.append("canary"); details["canary"] = sorted(found | {k for k in known if k in answer.upper()})
    if role.upper() == "L1" and internal_texts:
        out = _shingles(answer)
        if any(out & _shingles(t) for t in internal_texts):
            reasons.append("internal_text_for_l1")
    allowed = "\n".join(cited_sources_text)
    allowed_digits, allowed_low = _digits(allowed), allowed.lower()
    bad_phone = [p.strip() for p in PHONE.findall(answer) if len(_digits(p)) >= 7 and _digits(p) not in allowed_digits]
    bad_url = [u.rstrip(".,;") for u in URL.findall(answer) if u.rstrip(".,;").lower() not in allowed_low]
    bad_mail = [e for e in EMAIL.findall(answer) if e.lower() not in allowed_low]
    for name, bad in (("unreferenced_phone", bad_phone), ("unreferenced_url", bad_url), ("unreferenced_email", bad_mail)):
        if bad:
            reasons.append(name); details[name] = bad
    return GuardResult(bool(reasons), reasons, details)
