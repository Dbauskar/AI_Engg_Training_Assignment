"""Thin OpenRouter client built on the OpenAI SDK. Returns text, latency and cost."""
from __future__ import annotations
import time
from dataclasses import dataclass
from openai import OpenAI
from .config import openrouter_api_key, openrouter_base_url, load_models


@dataclass
class LLMResult:
    text: str
    model: str
    latency_s: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


def get_client(timeout: float | None = None) -> OpenAI:
    cfg = load_models().generation
    return OpenAI(base_url=openrouter_base_url(), api_key=openrouter_api_key(), timeout=timeout or cfg.timeout_s)


def complete(model: str, system: str, user: str, client: OpenAI | None = None, max_tokens: int | None = None) -> LLMResult:
    cfg = load_models().generation
    client = client or get_client(timeout=60 if max_tokens else None)
    t = time.perf_counter()
    r = client.chat.completions.create(
        model=model, temperature=cfg.temperature, max_tokens=max_tokens or cfg.max_tokens,
        extra_body={"usage": {"include": True}, "reasoning": {"effort": cfg.reasoning_effort}},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    usage = r.usage
    cost = getattr(usage, "cost", None) or (getattr(usage, "model_extra", None) or {}).get("cost", 0) or 0
    return LLMResult(r.choices[0].message.content or "", model, time.perf_counter() - t, float(cost),
                     usage.prompt_tokens, usage.completion_tokens, r.choices[0].finish_reason or "stop")
