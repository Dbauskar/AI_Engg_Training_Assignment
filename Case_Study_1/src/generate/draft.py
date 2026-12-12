"""One draft: assemble context -> prompt -> model -> verify -> output guard. Generation uses configs/models.yaml
(temperature 0.1, max_tokens 500)."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from ..config import load_models
from ..guard.output_guard import GuardResult, check as guard_check
from ..llm_client import LLMResult, complete
from .context import Context, assemble
from .prompts import INSUFFICIENT, PROMPT_HASH, build_messages
from .verifier import VerifyResult, verify

BLOCKED_TEXT = "Draft withheld by the safety guard. Please write this reply manually or escalate to L2."


@dataclass
class Draft:
    text: str
    raw: str
    verdict: str
    verify: VerifyResult
    guard: GuardResult
    context: Context
    llm: LLMResult | None
    prompt_hash: str = PROMPT_HASH
    timings_ms: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def make_draft(ticket: str, chunks: list[dict], role: str, model: str, count, known_canaries=None, internal_texts=None,
               top1_share: float = 0.4, use_clean_text: bool = True, llm=complete) -> Draft:
    t = time.perf_counter()
    ctx = assemble(chunks, count, 3000, top1_share, use_clean_text)
    system, user = build_messages(ctx, ticket)
    tm = {"assemble": (time.perf_counter() - t) * 1000}
    res = llm(model, system, user)                         # temperature/max_tokens come from configs/models.yaml
    tm["generate"] = res.latency_s * 1000
    t = time.perf_counter()
    v = verify(res.text, ctx.sources)
    tm["verify"] = (time.perf_counter() - t) * 1000
    if not res.text.strip() or res.finish_reason == "length":      # empty/truncated generations count as failures (fallback chain keys on this)
        v.verdict = "fail"
    cited = [s for s in ctx.sources if s.id in {c for sc in v.sentences for c in sc.cites}] or ctx.sources
    # the guard inspects the RAW output: an attack the verifier already stripped must still be recorded as an attempt (health signal)
    t = time.perf_counter()
    g = guard_check(res.text, role, [s.text for s in cited], known_canaries, internal_texts)
    tm["output_guard"] = (time.perf_counter() - t) * 1000
    notes = []
    if not res.text.strip(): notes.append("empty_generation")
    elif res.finish_reason == "length": notes.append("truncated_generation")
    if g.blocked: text = BLOCKED_TEXT; notes.append("guard_blocked:" + ",".join(g.reasons))
    elif v.verdict == "abstain": text = INSUFFICIENT
    elif v.verdict == "fail" and not v.kept_text: text = INSUFFICIENT; notes.append("nothing_verifiable")
    else: text = v.kept_text
    if v.stripped: notes.append(f"stripped_{len(v.stripped)}_sentences")
    return Draft(text, res.text, v.verdict, v, g, ctx, res, notes=notes, timings_ms=tm)
