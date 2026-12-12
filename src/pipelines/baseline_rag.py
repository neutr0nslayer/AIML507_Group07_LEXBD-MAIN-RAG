from __future__ import annotations

import json
from typing import Any

from src.config import Settings
from src.llm.client import DeepSeekClient
from src.retrieval.hybrid_retriever import HybridRetriever
from src.schemas import ScoredPassage

_BASELINE_SYSTEM_PROMPT = """You are a Bangladesh labor law compliance assistant.
Given a company HR policy clause, a user compliance question, and retrieved legal passages,
assess whether the policy complies with Bangladesh labor law.

Return ONLY valid JSON with keys:
{
  "compliance_status": "COMPLIANT" | "NON_COMPLIANT" | "PARTIALLY_COMPLIANT" | "AMBIGUOUS_POLICY" | "INSUFFICIENT_EVIDENCE",
  "severity": "HIGH" | "MEDIUM" | "LOW" | "N/A",
  "summary": "concise explanation of compliance or violation",
  "cited_sections": ["e.g. BLA 2006 Section 118", "Act 2026 Section 28"],
  "supporting_quotes": ["short verbatim quote from retrieved passages"],
  "limitations": "any caveats or missing context"
}"""


def _format_passages(passages: list[ScoredPassage]) -> str:
    blocks = []
    for i, p in enumerate(passages, start=1):
        ch = p.chunk
        tags = f" [{' | '.join(p.temporal_tags)}]" if p.temporal_tags else ""
        blocks.append(
            f"[{i}] {ch.act_name} — Section/Rule {ch.section_number} ({ch.section_title}){tags}\n"
            f"{ch.text_en or ch.text_bn or ''}"
        )
    return "\n\n---\n\n".join(blocks)


def run_baseline_e1(
    question: str,
    policy_text: str,
    retriever: HybridRetriever,
    llm: DeepSeekClient,
    settings: Settings,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    E1: Conventional Single-Agent RAG Baseline.
    Uses standard dense-only top-5 retrieval (no amendment linking, no adaptive filter,
    no Reviewer/Verifier agents) and a single LLM generation call.
    """
    query = f"{question}\n{policy_text[:500]}"
    dense_hits = retriever.dense.search(query, top_k=top_k)
    passages = [
        ScoredPassage(chunk=ch, rrf_score=round(score, 4)) for ch, score in dense_hits
    ]

    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"COMPANY POLICY CLAUSE:\n{policy_text}\n\n"
        f"RETRIEVED LEGAL PASSAGES:\n{_format_passages(passages)}"
    )
    resp = llm.with_model(settings.llm.model_for("baseline_e1")).chat(
        system_prompt=_BASELINE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        json_mode=True,
    )

    try:
        parsed = json.loads(resp.content)
    except json.JSONDecodeError:
        parsed = {"compliance_status": "INSUFFICIENT_EVIDENCE", "summary": resp.content}

    return {
        "pipeline": "E1_BASELINE",
        "result": parsed,
        "retrieved_chunks": [p.chunk.chunk_id for p in passages],
        "metrics": resp.metrics.__dict__,
        "disclaimer": settings.app.disclaimer,
    }
