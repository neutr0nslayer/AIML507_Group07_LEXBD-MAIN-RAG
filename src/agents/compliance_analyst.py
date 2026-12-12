from __future__ import annotations

import json
from typing import Any

from src.agents.prompts import COMPLIANCE_ANALYST_SYSTEM
from src.llm.client import DeepSeekClient, LLMCallMetrics
from src.schemas import ScoredPassage


def format_passages_for_agents(passages: list[ScoredPassage]) -> str:
    blocks = []
    for i, p in enumerate(passages, start=1):
        ch = p.chunk
        tags = f" | TAGS: {', '.join(p.temporal_tags)}" if p.temporal_tags else ""
        blocks.append(
            f"[{i}] chunk_id={ch.chunk_id} | {ch.act_name} | Section/Rule {ch.section_number} "
            f"({ch.section_title}){tags}\n"
            f"{ch.text_en or ch.text_bn or ''}"
        )
    return "\n\n---\n\n".join(blocks)


def run_compliance_analyst(
    question: str,
    policy_text: str,
    passages: list[ScoredPassage],
    llm: DeepSeekClient,
) -> tuple[dict[str, Any], LLMCallMetrics]:
    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"COMPANY POLICY CLAUSE:\n{policy_text}\n\n"
        f"FILTERED STATUTORY PASSAGES:\n{format_passages_for_agents(passages)}"
    )
    resp = llm.chat(
        system_prompt=COMPLIANCE_ANALYST_SYSTEM,
        user_prompt=user_prompt,
        json_mode=True,
        max_tokens=1800,
    )
    try:
        findings = json.loads(resp.content)
    except json.JSONDecodeError:
        findings = {
            "preliminary_status": "INSUFFICIENT_EVIDENCE",
            "severity": "N/A",
            "findings": [],
            "raw_output": resp.content,
        }
    return findings, resp.metrics
