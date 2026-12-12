from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import Settings

# Approximate DeepSeek-V3 / deepseek-chat pricing (USD per 1M tokens)
_PRICE_INPUT_PER_M = 0.27
_PRICE_CACHE_HIT_PER_M = 0.07
_PRICE_OUTPUT_PER_M = 1.10


@dataclass
class LLMCallMetrics:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_seconds: float = 0.0
    estimated_cost_usd: float = 0.0


@dataclass
class LLMResponse:
    content: str
    metrics: LLMCallMetrics
    logprobs: list[dict[str, Any]] = field(default_factory=list)


class DeepSeekClient:
    """OpenAI-compatible DeepSeek client with cost, latency, and logprobs tracking."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.deepseek_api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set in environment or .env")
        self.client = OpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            timeout=settings.llm.timeout_seconds,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        logprobs: bool = False,
        top_logprobs: int | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.settings.llm.model,
            "temperature": self.settings.llm.temperature if temperature is None else temperature,
            "max_tokens": self.settings.llm.max_tokens if max_tokens is None else max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if logprobs:
            kwargs["logprobs"] = True
            if top_logprobs is not None:
                kwargs["top_logprobs"] = top_logprobs

        resp = self.client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - t0

        usage = resp.usage
        prompt_toks = getattr(usage, "prompt_tokens", 0) or 0
        comp_toks = getattr(usage, "completion_tokens", 0) or 0
        cached_toks = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
        uncached_toks = max(0, prompt_toks - cached_toks)
        cost = (
            (uncached_toks / 1_000_000) * _PRICE_INPUT_PER_M
            + (cached_toks / 1_000_000) * _PRICE_CACHE_HIT_PER_M
            + (comp_toks / 1_000_000) * _PRICE_OUTPUT_PER_M
        )

        choice = resp.choices[0]
        content = (choice.message.content or "").strip()

        parsed_logprobs: list[dict[str, Any]] = []
        if logprobs and getattr(choice, "logprobs", None) and choice.logprobs.content:
            for tok_info in choice.logprobs.content:
                top_map = {
                    t.token: float(t.logprob)
                    for t in (tok_info.top_logprobs or [])
                    if math.isfinite(t.logprob)
                }
                parsed_logprobs.append(
                    {"token": tok_info.token, "logprob": float(tok_info.logprob), "top": top_map}
                )

        return LLMResponse(
            content=content,
            metrics=LLMCallMetrics(
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                cached_tokens=cached_toks,
                latency_seconds=round(latency, 3),
                estimated_cost_usd=round(cost, 6),
            ),
            logprobs=parsed_logprobs,
        )
