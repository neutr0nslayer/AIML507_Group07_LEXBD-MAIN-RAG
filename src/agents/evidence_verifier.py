from __future__ import annotations

import json
import re
from typing import Any

from src.agents.compliance_analyst import format_passages_for_agents
from src.agents.prompts import EVIDENCE_VERIFIER_SYSTEM
from src.llm.client import DeepSeekClient, LLMCallMetrics
from src.schemas import ScoredPassage


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def verify_citations_programmatically(
    report: dict[str, Any],
    passages: list[ScoredPassage],
) -> dict[str, Any]:
    """
    Deterministic non-LLM guardrail:
      1. Verifies every cited `chunk_id` actually exists in the retrieved passages.
      2. Verifies every `supporting_quotes` item appears verbatim (whitespace-normalized)
         inside its cited passage (or any retrieved passage).
    """
    by_id = {p.chunk.chunk_id: p.chunk for p in passages}
    all_texts_norm = {
        cid: _normalize_ws(ch.text_en or ch.text_bn or "") for cid, ch in by_id.items()
    }

    cited_ids = report.get("cited_chunk_ids", []) or []
    valid_ids = [cid for cid in cited_ids if cid in by_id]
    invalid_ids = [cid for cid in cited_ids if cid not in by_id]

    quote_checks = []
    verified_quotes = 0
    raw_quotes = report.get("supporting_quotes", []) or []
    for item in raw_quotes:
        if isinstance(item, str):
            q_text = item
            q_cid = ""
        else:
            q_text = str(item.get("quote", ""))
            q_cid = str(item.get("chunk_id", ""))

        q_norm = _normalize_ws(q_text)
        matched = False
        if q_norm and len(q_norm) >= 8:
            if q_cid in all_texts_norm and q_norm in all_texts_norm[q_cid]:
                matched = True
            else:
                matched = any(q_norm in txt for txt in all_texts_norm.values())
        if matched:
            verified_quotes += 1
        quote_checks.append(
            {
                "chunk_id": q_cid,
                "quote": q_text,
                "verified": matched,
            }
        )

    total_quotes = len(quote_checks)
    guardrail = {
        "valid_chunk_ids": valid_ids,
        "invalid_chunk_ids": invalid_ids,
        "quote_checks": quote_checks,
        "quote_match_rate": round(verified_quotes / total_quotes, 3) if total_quotes else 1.0,
        "passed": len(invalid_ids) == 0 and (total_quotes == 0 or verified_quotes > 0),
    }
    report["cited_chunk_ids"] = valid_ids
    report["verification_guardrail"] = guardrail
    return report


def run_evidence_verifier(
    question: str,
    policy_text: str,
    passages: list[ScoredPassage],
    candidate_findings: dict[str, Any],
    review_critique: dict[str, Any],
    llm: DeepSeekClient,
) -> tuple[dict[str, Any], LLMCallMetrics]:
    if not passages:
        return (
            {
                "compliance_status": "INSUFFICIENT_EVIDENCE",
                "severity": "N/A",
                "confidence": 0.9,
                "summary": (
                    "No retrieved Bangladesh labor law passages met the evidentiary relevance "
                    "threshold for this policy clause."
                ),
                "detailed_findings": [],
                "cited_sections": [],
                "cited_chunk_ids": [],
                "supporting_quotes": [],
                "amendment_2026_impact": "None",
                "limitations": "Query appears outside the scope of BLA 2006 / BLR 2015 / Act 43 of 2026.",
                "verification_guardrail": {
                    "valid_chunk_ids": [],
                    "invalid_chunk_ids": [],
                    "quote_checks": [],
                    "quote_match_rate": 1.0,
                    "passed": True,
                },
            },
            LLMCallMetrics(),
        )

    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"COMPANY POLICY CLAUSE:\n{policy_text}\n\n"
        f"VERIFIED STATUTORY PASSAGES:\n{format_passages_for_agents(passages)}\n\n"
        f"AGENT 2 CANDIDATE FINDINGS:\n{json.dumps(candidate_findings, ensure_ascii=False, indent=2)}\n\n"
        f"AGENT 3 CRITICAL REVIEW:\n{json.dumps(review_critique, ensure_ascii=False, indent=2)}"
    )
    resp = llm.chat(
        system_prompt=EVIDENCE_VERIFIER_SYSTEM,
        user_prompt=user_prompt,
        json_mode=True,
        max_tokens=4096,
    )
    try:
        report = json.loads(resp.content)
    except json.JSONDecodeError:
        # Best-effort recovery if output was truncated mid-JSON
        raw = resp.content
        m_status = re.search(r'"compliance_status"\s*:\s*"([^"]+)"', raw)
        m_sev = re.search(r'"severity"\s*:\s*"([^"]+)"', raw)
        m_conf = re.search(r'"confidence"\s*:\s*([0-9.]+)', raw)
        m_sum = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
        report = {
            "compliance_status": m_status.group(1) if m_status else "INSUFFICIENT_EVIDENCE",
            "severity": m_sev.group(1) if m_sev else "N/A",
            "confidence": float(m_conf.group(1)) if m_conf else 0.0,
            "summary": m_sum.group(1).replace('\\"', '"') if m_sum else raw,
            "cited_sections": [],
            "cited_chunk_ids": [],
            "supporting_quotes": [],
            "limitations": "Verifier response was truncated; partial fields recovered.",
        }

    report = verify_citations_programmatically(report, passages)
    return report, resp.metrics
