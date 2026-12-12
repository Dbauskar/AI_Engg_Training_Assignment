"""Model router: features -> cheap or strong model, with a verifier-driven cascade, a session cost cap and circuit-breaker awareness."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path
import yaml
from ..config import ROOT, load_models

CODE = re.compile(r"\bE-\d{4}\b", re.I)
MULTI = re.compile(r"\b(also|another (issue|problem)|two (separate )?(issues|problems)|second (issue|problem)|on top of that)\b|\(1\)|\b1\)", re.I)


def load_policy(path: Path | None = None) -> dict:
    return yaml.safe_load((path or ROOT / "configs/router.yaml").read_text())


@dataclass
class RouteFeatures:
    confidence_band: str = "High"
    confidence_score: float = 1.0
    conflict: bool = False
    injection_flag: bool = False
    internal_doc: bool = False
    multi_error_codes: bool = False
    long_query: bool = False
    multi_problem: bool = False
    spans_many_docs: bool = False
    session_spend: float = 0.0

    @property
    def complex(self) -> bool:
        return self.multi_error_codes or self.long_query or self.multi_problem or self.spans_many_docs

    def reasons_complex(self) -> list[str]:
        return [n for n in ("multi_error_codes", "long_query", "multi_problem", "spans_many_docs") if getattr(self, n)]


@dataclass
class RouteDecision:
    tier: str                         # cheap | strong
    model: str
    reason: str
    features: RouteFeatures
    skipped: list[str] = field(default_factory=list)      # models skipped because their breaker was open
    cascade_allowed: bool = True

    def as_dict(self) -> dict:
        return dict(tier=self.tier, model=self.model, reason=self.reason, skipped=self.skipped, cascade_allowed=self.cascade_allowed,
                    features={k: v for k, v in self.features.__dict__.items()})


def extract_features(query: str, hits: list[dict], band: str, score: float, conflict: bool, session_spend: float, policy: dict | None = None) -> RouteFeatures:
    pol = (policy or load_policy())["complexity"]
    non_ticket_docs = {h["doc_id"] for h in hits if h.get("source_type", "") != "ticket" and not str(h["doc_id"]).startswith("T-")}
    return RouteFeatures(
        confidence_band=band, confidence_score=score, conflict=conflict,
        injection_flag=any(h.get("injection_flag") for h in hits), internal_doc=any(h.get("access_tier") == "internal" for h in hits),
        multi_error_codes=len({c.upper() for c in CODE.findall(query)}) >= pol["multi_error_codes"],
        long_query=len(query.split()) >= pol["long_query_words"],
        multi_problem=bool(pol.get("multi_problem_markers")) and bool(MULTI.search(query)),
        spans_many_docs=len(non_ticket_docs) > pol["max_non_ticket_docs"], session_spend=session_spend)


def decide(f: RouteFeatures, policy: dict | None = None, is_open=lambda model: False, force_tier: str | None = None) -> RouteDecision:
    """`is_open(model)` tells whether a model's circuit breaker is open; the next healthy model is used instead."""
    pol = policy or load_policy(); m = load_models()
    models = {"cheap": m.cheap, "strong": m.strong}
    risks = [r for r in pol["high_risk_to_strong"] if getattr(f, r)]
    cap_hit = f.session_spend > pol["cost_cap_usd"]
    if force_tier in models: tier, reason = force_tier, f"forced_{force_tier}"
    elif risks: tier, reason = "strong", "high_risk:" + "+".join(risks)
    elif cap_hit: tier, reason = "cheap", "cost_cap"
    elif f.confidence_band == "Low" or f.confidence_score < pol["low_confidence_below"]: tier, reason = "strong", "low_confidence"
    elif f.complex: tier, reason = "strong", "complex:" + "+".join(f.reasons_complex())
    else: tier, reason = "cheap", "default_simple"
    skipped = []
    order = [tier, "cheap" if tier == "strong" else "strong"]
    chosen = None
    for t in order:                               # next healthy model; the cross-provider fallbacks are handled by the fallback chain
        if is_open(models[t]): skipped.append(models[t])
        elif chosen is None: chosen = t
    if chosen is None: chosen = tier              # everything open: still try the preferred one (the fallback chain will take over)
    if chosen != tier: reason += f"|breaker_open:{models[tier]}"
    return RouteDecision(chosen, models[chosen], reason, f, skipped, cascade_allowed=not cap_hit and force_tier is None)


def needs_cascade(decision: RouteDecision, verify_verdict: str, pass_rate: float, forged: list[str], guard_blocked: bool, policy: dict | None = None) -> bool:
    """A cheap draft that failed verification is re-run once on the strong model. Never cascade a guard block (that is an attack signal,
    not a quality problem), an abstention, or when the cost cap is hit."""
    pol = (policy or load_policy())["cascade"]
    if not pol["enabled"] or decision.tier != "cheap" or not decision.cascade_allowed or guard_blocked or verify_verdict == "abstain": return False
    return bool(forged) or pass_rate < pol["min_pass_rate"] or verify_verdict == "fail"


@dataclass
class SessionLedger:
    """Running spend per session id (in memory; the same numbers can be rebuilt from traces by session_id)."""
    spend: dict[str, float] = field(default_factory=dict)

    def add(self, session: str, usd: float) -> None:
        self.spend[session] = self.spend.get(session, 0.0) + usd

    def get(self, session: str) -> float:
        return self.spend.get(session, 0.0)


def cost_if_strong(prompt_tokens: int, completion_tokens: int) -> float | None:
    m = load_models()
    p = m.pricing_per_mtok.get(m.strong)
    return None if not p else (prompt_tokens * p["in"] + completion_tokens * p["out"]) / 1e6
