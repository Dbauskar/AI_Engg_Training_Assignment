"""Fallback chain (plan section 10.3). Failures are detected at the real call sites; simulation env vars raise inside them.
  primary model fails -> retry once -> cross-provider fallback model -> local Ollama (optional) -> extractive draft (top excerpts, no LLM)
  vector store fails/times out -> BM25-only retrieval -> nothing retrievable -> insufficient evidence
Every path still goes through the verifier and the output guard (the pipeline feeds fallback text into make_draft)."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from ..config import load_models
from ..llm_client import LLMResult, complete
from ..obs.tracer import log_event

EXTRACTIVE_LABEL = "Auto-draft unavailable - source excerpts"
KEYWORD_LABEL = "Keyword-only retrieval"


class AllModelsFailed(RuntimeError):
    pass


class SimulatedFailure(RuntimeError):
    pass


def simulate(name: str) -> str:
    """SIMULATE_LLM_FAILURE=primary|all, SIMULATE_RETRIEVER_TIMEOUT=1, SIMULATE_RERANK_FAILURE=1 (read at call time)."""
    return os.environ.get("SIMULATE_" + name, "").strip().lower()


@dataclass
class FallbackState:
    events: list[str] = field(default_factory=list)
    used_model: str = ""

    def add(self, ev: str, **data) -> None:
        self.events.append(ev); log_event(ev, **data)


def _call(llm, model: str, system: str, user: str, primary: str) -> LLMResult:
    sim = simulate("LLM_FAILURE")
    if sim == "all" or (sim == "primary" and model == primary):
        raise SimulatedFailure(f"simulated LLM failure for {model}")
    return llm(model, system, user)


def resilient_llm(llm=None, primary: str = "", breakers=None, state: FallbackState | None = None, retries: int | None = None, ollama_client=None):
    """Wrap an LLM callable: retry the primary, then try the cross-provider fallback of its tier. Raises AllModelsFailed.
    Breakers (if given) record each model outcome and an open breaker skips that model."""
    llm = llm or complete
    m = load_models()
    state = state if state is not None else FallbackState()
    retries = m.generation.retries if retries is None else retries
    fb = m.fallback["strong" if primary == m.strong else "cheap"]

    def run(model: str, system: str, user: str) -> LLMResult:
        chain = [(primary or model, 1 + retries), (fb, 1)]
        last = None
        for name, tries in chain:
            if breakers is not None and breakers.is_open(name) and name != chain[-1][0]:
                state.add("breaker_skip", model=name); continue
            for _ in range(tries):
                try:
                    r = _call(llm, name, system, user, primary or model)
                except Exception as e:                                   # timeout, 5xx, 429, simulated
                    last = e
                    if breakers is not None: breakers.get(name).record_failure()
                    continue
                if breakers is not None: breakers.get(name).record_success()
                if name != (primary or model):
                    state.add("fallback_llm", primary=primary or model, used=name)
                state.used_model = name
                return r
        local = ollama_llm(ollama_client)
        if local is not None and simulate("LLM_FAILURE") != "all_incl_local":
            try:
                r = local(model, system, user); state.add("fallback_ollama", model=r.model); state.used_model = r.model; return r
            except Exception as e:
                last = e
        raise AllModelsFailed(str(last))
    return run


def ollama_llm(client=None):
    """Optional last LLM hop: a local Ollama model through its OpenAI-compatible endpoint. Enabled by OLLAMA_MODEL
    (e.g. llama3.1:8b); OLLAMA_BASE_URL defaults to http://localhost:11434/v1. Returns None when not configured."""
    model = os.environ.get("OLLAMA_MODEL", "").strip()
    if not model: return None
    def run(_model: str, system: str, user: str) -> LLMResult:
        import time
        from openai import OpenAI
        c = client or OpenAI(base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key="ollama", timeout=30)
        t = time.perf_counter()
        r = c.chat.completions.create(model=model, temperature=0.1, max_tokens=500,
                                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        u = r.usage
        return LLMResult(r.choices[0].message.content or "", "ollama/" + model, time.perf_counter() - t, 0.0,
                         getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0), r.choices[0].finish_reason or "stop")
    return run


def extractive_llm(hits: list[dict], n: int = 3, chars: int = 350):
    """An 'LLM' that quotes the top excerpts verbatim with citations, so the verifier and guard still run on it."""
    def run(model: str, system: str, user: str) -> LLMResult:
        parts = []
        for i, h in enumerate(hits[:n], 1):
            txt = " ".join((h.get("clean_text") or h["text"]).split())[:chars].rsplit(" ", 1)[0]
            parts.append(f"{txt} [S{i}]")
        return LLMResult("\n".join(parts) or "", "extractive", 0.0, 0.0, 0, 0, "stop")
    return run


def bm25_only_retrieval(query: str, cfg, role: str, index: str):
    """Used when the dense/vector store fails or times out. Gate: need at least one strong keyword hit."""
    from ..retrieve.bm25 import bm25_search
    from ..retrieve.conflict import detect
    from ..retrieve.hybrid import Retrieval
    hits = bm25_search(query, index, role, cfg.retrieval.get("final_k", 5))
    for h in hits: h.setdefault("score", 0.0)
    exact = any(h["bm25"] >= cfg.retrieval.get("min_bm25_exact", 8.0) for h in hits)
    return Retrieval(hits, detect(hits), not exact, 0.7 if exact else 0.0, {}, ["keyword_only_retrieval"])


def retrieve_with_fallback(search, query: str, cfg, role: str, index: str, state: FallbackState):
    """`search(query, cfg, role, index)` is the normal retriever. Any exception (or simulated timeout) -> BM25-only -> none."""
    try:
        if simulate("RETRIEVER_TIMEOUT"): raise TimeoutError("simulated vector-store timeout")
        return search(query, cfg, role, index)
    except Exception as e:
        state.add("fallback_bm25", error=type(e).__name__)
        try:
            return bm25_only_retrieval(query, cfg, role, index)
        except Exception:
            state.add("fallback_none")
            from ..retrieve.conflict import ConflictInfo
            from ..retrieve.hybrid import Retrieval
            return Retrieval([], ConflictInfo(), True, 0.0, {}, ["retrieval_unavailable"])
