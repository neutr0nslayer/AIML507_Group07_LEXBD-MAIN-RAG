from __future__ import annotations

import json
from typing import Any

from src.agents.prompts import QUERY_PLANNER_SYSTEM
from src.llm.client import DeepSeekClient, LLMCallMetrics


def run_query_planner(
    question: str,
    policy_text: str,
    llm: DeepSeekClient,
    reviewer_followup: list[str] | None = None,
) -> tuple[dict[str, Any], LLMCallMetrics]:
    followup_block = ""
    if reviewer_followup:
        followup_block = (
            "\n\nREVIEWER MISSING-CONTEXT REQUESTS (prioritize these in sub_queries):\n"
            + "\n".join(f"- {q}" for q in reviewer_followup)
        )

    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"COMPANY POLICY CLAUSE:\n{policy_text[:1200]}"
        f"{followup_block}"
    )
    resp = llm.chat(
        system_prompt=QUERY_PLANNER_SYSTEM,
        user_prompt=user_prompt,
        json_mode=True,
        max_tokens=600,
    )
    try:
        plan = json.loads(resp.content)
    except json.JSONDecodeError:
        plan = {
            "legal_domains": ["General"],
            "worker_category": "unspecified",
            "sub_queries": reviewer_followup or [question],
            "reasoning": "fallback parse",
        }
    if not plan.get("sub_queries"):
        plan["sub_queries"] = reviewer_followup or [question]
    return plan, resp.metrics
