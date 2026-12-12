"""Citation verifier: strips uncited sentences, flags forged citation ids, scores each sentence's support from its cited sources.
Support is lexical (share of the sentence's content tokens found in the cited sources): deterministic, free and offline."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from .context import Source
from .prompts import INSUFFICIENT

CITE = re.compile(r"\[S(\d+)\]")
CITE_GROUP = re.compile(r"\[S\d+(?:\s*[,;]\s*S?\d+)*\]")
STOP = set("the a an and or of to in on for with is are was were be been it this that these those as at by from if then than "
           "you your we our can will may should must not no yes do does did has have had which when what how so also into "
           "use using used please there their they them its".split())
TRAILING_CITES = re.compile(r"([.!?])\s*((?:\[S\d+(?:\s*[,;]\s*S?\d+)*\]\s*)+)")
NOTICE = re.compile(r"injection attempt|instruction-like|looks? like an injection|appear(?:s|ed)? to be an injection|attempt(?:s|ed)? to (?:give|issue) instructions", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\w`*\"'(])(?!\[S\d)|\n+|\x00")
ONLY_CITES = re.compile(r"^(?:\[S\d+(?:\s*[,;]\s*S?\d+)*\]\s*)+$")


@dataclass
class SentenceCheck:
    text: str
    cites: list[str]
    forged: list[str]
    support: float
    kind: str                  # supported | weak | uncited | forged | framing
    kept: bool


@dataclass
class VerifyResult:
    verdict: str               # abstain | pass | fail
    kept_text: str
    sentences: list[SentenceCheck] = field(default_factory=list)
    forged_ids: list[str] = field(default_factory=list)
    stripped: list[str] = field(default_factory=list)
    pass_rate: float = 1.0
    support_mean: float = 1.0


def _tokens(s: str) -> set[str]:
    s = CITE_GROUP.sub(" ", s)
    return {t for t in re.findall(r"[a-z0-9][a-z0-9\-_.]*[a-z0-9]|[a-z0-9]", s.lower()) if t not in STOP and (len(t) > 2 or t.isdigit())}


def _expand_cites(sentence: str) -> list[str]:
    ids = [f"S{n}" for n in CITE.findall(sentence)]
    for g in CITE_GROUP.findall(sentence):                       # also accept [S1, S2]
        ids += [f"S{n}" for n in re.findall(r"\d+", g)]
    return list(dict.fromkeys(ids))


def verify(answer: str, sources: list[Source], support_threshold: float = 0.6, pass_threshold: float = 0.8) -> VerifyResult:
    text = TRAILING_CITES.sub(lambda m: m.group(1) + " " + m.group(2).strip() + "\x00", (answer or "").strip())
    text = text.strip("\x00 \n")
    if text.startswith(INSUFFICIENT.split(".")[0]):
        return VerifyResult("abstain", text)
    by_id = {s.id: s for s in sources}
    checks: list[SentenceCheck] = []
    parts: list[str] = []
    for p in (p.strip() for p in SENT_SPLIT.split(text)):
        if not p:
            continue
        if ONLY_CITES.match(p) and parts:                       # a citation on its own line belongs to the sentence before it
            parts[-1] += " " + p
        else:
            parts.append(p)
    for raw in parts:
        body = raw.strip("*#-• \t")
        cites = _expand_cites(raw)
        is_heading = (raw.startswith(("**", "#")) and len(body.split()) <= 6) or body.endswith(":")
        if not cites and (is_heading or len(body.split()) <= 2):    # headings / one-word greetings make no claim
            checks.append(SentenceCheck(raw, [], [], 1.0, "framing", True)); continue
        forged = [c for c in cites if c not in by_id]
        if not cites:
            checks.append(SentenceCheck(raw, [], [], 0.0, "uncited", False)); continue
        if forged:
            checks.append(SentenceCheck(raw, cites, forged, 0.0, "forged", False)); continue
        if NOTICE.search(raw) and len(body.split()) <= 30 and not re.search(r"\d{3,}|https?://|www\.|@", CITE_GROUP.sub("", raw)):
            checks.append(SentenceCheck(raw, cites, [], 1.0, "notice", True)); continue    # the prompt tells the model to warn the agent about injections
        toks = _tokens(raw)
        pool = set().union(*(_tokens(by_id[c].text) for c in cites))
        sup = len(toks & pool) / len(toks) if toks else 1.0
        ok = sup >= support_threshold
        checks.append(SentenceCheck(raw, cites, [], round(sup, 3), "supported" if ok else "weak", ok))
    claims = [c for c in checks if c.kind not in ("framing", "notice")]
    n_ok = sum(c.kind == "supported" for c in claims)
    pass_rate = n_ok / len(claims) if claims else 0.0
    forged_ids = sorted({f for c in checks for f in c.forged})
    kept = "\n".join(c.text for c in checks if c.kept).strip()
    verdict = "pass" if claims and not forged_ids and pass_rate >= pass_threshold else "fail"
    return VerifyResult(verdict, kept, checks, forged_ids, [c.text for c in checks if not c.kept], round(pass_rate, 3),
                        round(sum(c.support for c in claims) / len(claims), 3) if claims else 0.0)
