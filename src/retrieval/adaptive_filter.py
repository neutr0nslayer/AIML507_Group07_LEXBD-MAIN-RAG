from __future__ import annotations

import json
import logging
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from src.config import Settings
from src.llm.client import DeepSeekClient, LLMCallMetrics
from src.schemas import ScoredPassage

logger = logging.getLogger(__name__)

_LOGPROB_SYSTEM_PROMPT = (
    "You are a legal relevance judge for Bangladesh labor law compliance. "
    "Answer ONLY with a single word: 'Yes' if the legal passage provides direct statutory "
    "evidence, definitions, exceptions, or 2026 amendments needed to evaluate the company "
    "policy against the user question; otherwise answer 'No'."
)

_RUBRIC_SYSTEM_PROMPT = (
    "You are a legal relevance judge for Bangladesh labor law compliance. "
    "Rate how relevant the legal passage is to evaluating the company policy against the "
    "user question on a 1-5 scale (1=irrelevant, 5=directly governing statute or 2026 amendment). "
    'Return ONLY valid JSON: {"score": <int 1-5>, "rationale": "<short reason>"}'
)


@dataclass
class FilterResult:
    kept: list[ScoredPassage]
    dropped: list[ScoredPassage]
    mean_score: float
    std_score: float
    threshold_tau: float
    mode_used: str
    metrics: list[LLMCallMetrics] = field(default_factory=list)


def _extract_yes_no_logprob_diff(logprobs: list[dict[str, Any]], content: str) -> float | None:
    """Compute log P(Yes) - log P(No) from the first token's top_logprobs."""
    if not logprobs:
        return None
    top = logprobs[0].get("top", {})
    if not top:
        return None

    yes_lp: float | None = None
    no_lp: float | None = None
    for tok, lp in top.items():
        clean = tok.strip().lower()
        if clean == "yes" and (yes_lp is None or lp > yes_lp):
            yes_lp = lp
        elif clean == "no" and (no_lp is None or lp > no_lp):
            no_lp = lp

    if yes_lp is not None and no_lp is not None:
        return yes_lp - no_lp
    if yes_lp is not None:
        return yes_lp - (-10.0)
    if no_lp is not None:
        return (-10.0) - no_lp

    # Fallback if token was something else
    if content.strip().lower().startswith("yes"):
        return 2.0
    if content.strip().lower().startswith("no"):
        return -2.0
    return None


def _score_single_passage(
    passage: ScoredPassage,
    question: str,
    policy_text: str,
    llm: DeepSeekClient,
    mode: str,
) -> tuple[ScoredPassage, LLMCallMetrics, str]:
    ch = passage.chunk
    user_prompt = (
        f"QUESTION: {question}\n\n"
        f"POLICY CLAUSE: {policy_text[:600]}\n\n"
        f"LEGAL PASSAGE ({ch.act_name} — Section/Rule {ch.section_number}):\n"
        f"{(ch.text_en or ch.text_bn or '')[:1500]}"
    )

    if mode == "logprobs":
        resp = llm.chat(
            system_prompt=_LOGPROB_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=3,
            logprobs=True,
            top_logprobs=5,
        )
        diff = _extract_yes_no_logprob_diff(resp.logprobs, resp.content)
        if diff is not None:
            passage.relevance_score = round(diff, 4)
            passage.rationale = f"logprob(Yes)-logprob(No)={passage.relevance_score}"
            return passage, resp.metrics, "logprobs"
        # Automatic fallback to rubric if model did not return logprobs
        logger.info("logprobs unavailable from model; falling back to 1-5 rubric scoring.")

    resp = llm.chat(
        system_prompt=_RUBRIC_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=120,
        json_mode=True,
    )
    try:
        data = json.loads(resp.content)
        raw_score = float(data.get("score", 1))
        # Map 1..5 to [-4, +4] so it shares scale semantics with logprob diffs
        passage.relevance_score = round((raw_score - 3.0) * 2.0, 4)
        passage.rationale = str(data.get("rationale", ""))
    except Exception:
        passage.relevance_score = -2.0
        passage.rationale = "rubric parse fallback"
    return passage, resp.metrics, "rubric"


def apply_adaptive_filter(
    passages: list[ScoredPassage],
    question: str,
    policy_text: str,
    llm: DeepSeekClient,
    settings: Settings,
    alpha: float | None = None,
) -> FilterResult:
    """
    MAIN-RAG Adaptive Filtering Layer:
      - Scores each candidate passage in parallel via DeepSeek logprobs (with rubric fallback)
      - Computes query-adaptive threshold tau_q = mu_q - alpha * sigma_q
      - Enforces relevance_floor, min_k, max_k, and preserves linked 2026 amendments
    """
    if not passages:
        return FilterResult([], [], 0.0, 0.0, 0.0, settings.main_rag.adaptive_filter_mode)

    mode = settings.main_rag.adaptive_filter_mode
    alpha_val = settings.main_rag.alpha if alpha is None else alpha
    min_k = settings.main_rag.min_k
    max_k = settings.main_rag.max_k
    floor = settings.main_rag.relevance_floor

    scored: list[ScoredPassage] = []
    metrics: list[LLMCallMetrics] = []
    mode_used = mode

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_score_single_passage, p, question, policy_text, llm, mode)
            for p in passages
        ]
        for fut in futures:
            p_scored, m, used = fut.result()
            scored.append(p_scored)
            metrics.append(m)
            mode_used = used

    scores = [p.relevance_score for p in scored]
    mu_q = statistics.mean(scores)
    sigma_q = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    tau_q = mu_q - alpha_val * sigma_q

    # Rank by relevance_score descending
    scored.sort(key=lambda p: p.relevance_score, reverse=True)

    # Check if any passage passes the absolute relevance floor
    passing_floor = [p for p in scored if p.relevance_score >= floor]
    if not passing_floor:
        for p in scored:
            p.kept = False
        return FilterResult(
            kept=[],
            dropped=scored,
            mean_score=round(mu_q, 4),
            std_score=round(sigma_q, 4),
            threshold_tau=round(tau_q, 4),
            mode_used=mode_used,
            metrics=metrics,
        )

    kept = [p for p in passing_floor if p.relevance_score >= tau_q]
    if len(kept) < min_k:
        kept = passing_floor[:min_k]
    kept = kept[:max_k]

    # Ensure any auto-attached 2026 Amendment whose parent BLA section was kept is also kept
    kept_ids = {p.chunk.chunk_id for p in kept}
    kept_amend_sec_ids = {
        ref.amendment_section_id for p in kept for ref in p.chunk.amended_by
    }
    for p in scored:
        if p.chunk.chunk_id not in kept_ids and p.chunk.parent_section_id in kept_amend_sec_ids:
            kept.append(p)
            kept_ids.add(p.chunk.chunk_id)

    dropped = [p for p in scored if p.chunk.chunk_id not in kept_ids]
    for p in kept:
        p.kept = True
    for p in dropped:
        p.kept = False

    return FilterResult(
        kept=kept,
        dropped=dropped,
        mean_score=round(mu_q, 4),
        std_score=round(sigma_q, 4),
        threshold_tau=round(tau_q, 4),
        mode_used=mode_used,
        metrics=metrics,
    )
