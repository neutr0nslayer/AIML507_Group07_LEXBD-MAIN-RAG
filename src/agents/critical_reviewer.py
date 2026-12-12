from __future__ import annotations

import json
from typing import Any

from src.agents.compliance_analyst import format_passages_for_agents
from src.agents.prompts import CRITICAL_REVIEWER_SYSTEM
from src.llm.client import DeepSeekClient, LLMCallMetrics
from src.schemas import ScoredPassage


def run_critical_reviewer(
    question: str,
    policy_text: str,
    passages: list[ScoredPassage],
    candidate_findings: dict[str, Any],
    llm: DeepSeekClient,
) -> tuple[dict[str, Any], LLMCallMetrics]:
    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"COMPANY POLICY CLAUSE:\n{policy_text}\n\n"
        f"FILTERED STATUTORY PASSAGES:\n{format_passages_for_agents(passages)}\n\n"
        f"AGENT 2 CANDIDATE FINDINGS:\n{json.dumps(candidate_findings, ensure_ascii=False, indent=2)}"
    )
    resp = llm.chat(
        system_prompt=CRITICAL_REVIEWER_SYSTEM,
        user_prompt=user_prompt,
        json_mode=True,
        max_tokens=1000,
    )
    try:
        critique = json.loads(resp.content)
    except json.JSONDecodeError:
        critique = {
            "agrees_with_analyst": True,
            "critiques": [],
            "missed_exceptions": [],
            "temporal_override_issues": [],
            "needs_more_context": False,
            "followup_queries": [],
        }
    return critique, resp.metrics
