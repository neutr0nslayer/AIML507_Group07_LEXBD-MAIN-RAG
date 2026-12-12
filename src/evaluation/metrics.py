from __future__ import annotations

import re
import statistics
from typing import Any

from sklearn.metrics import accuracy_score, f1_score


def normalize_section_ref(ref: str) -> str:
    """Normalize statutory citations like 'BLA 2006 Section 118(1)' -> '118' or 'RULE_110'."""
    low = (ref or "").lower()
    m_rule = re.search(r"rule\s+(\d+[a-z]?)", low)
    if m_rule:
        return f"RULE_{m_rule.group(1).upper()}"
    m_sec = re.search(r"(?:section|sec\.?)\s*(\d+[a-z]?)", low)
    if m_sec:
        return f"SEC_{m_sec.group(1).upper()}"
    if "2026" in low:
        return "ACT_2026"
    return low.strip()


def extract_section_tokens_from_chunk_ids(chunk_ids: list[str]) -> set[str]:
    tokens: set[str] = set()
    for cid in chunk_ids:
        if "BLR_2015_RULE_" in cid:
            m = re.search(r"RULE_(\d+[A-Z]?)", cid)
            if m:
                tokens.add(f"RULE_{m.group(1)}")
        elif "BLA_2006_SEC_" in cid:
            m = re.search(r"SEC_(\d+[A-Z]?)", cid)
            if m:
                tokens.add(f"SEC_{m.group(1)}")
        elif "ACT_2026_" in cid:
            tokens.add("ACT_2026")
            m = re.search(r"SEC_(\d+[A-Z]?)", cid)
            if m:
                tokens.add(f"SEC_{m.group(1)}")
    return tokens


def compute_keyword_recall(text: str, required_keywords: list[str]) -> float:
    """Fraction of required_keywords present (case-insensitive) in the model's answer."""
    if not required_keywords:
        return 1.0
    low = (text or "").lower()
    hits = sum(1 for kw in required_keywords if kw.lower() in low)
    return round(hits / len(required_keywords), 4)


def compute_section_prf(
    predicted_sections: list[str],
    gold_sections: list[str],
) -> tuple[float, float, float]:
    gold_set = {normalize_section_ref(s) for s in gold_sections if s.strip()}
    pred_set = {normalize_section_ref(s) for s in predicted_sections if s.strip()}

    if not gold_set and not pred_set:
        return 1.0, 1.0, 1.0
    if not gold_set or not pred_set:
        return 0.0, 0.0, 0.0

    tp = len(gold_set & pred_set)
    prec = tp / len(pred_set)
    rec = tp / len(gold_set)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def compute_recall_at_k(
    retrieved_chunk_ids: list[str],
    gold_sections: list[str],
    k: int = 5,
) -> float:
    gold_set = {normalize_section_ref(s) for s in gold_sections if s.strip()}
    if not gold_set:
        return 1.0
    ret_tokens = extract_section_tokens_from_chunk_ids(retrieved_chunk_ids[:k])
    hits = len(gold_set & ret_tokens)
    return round(hits / len(gold_set), 4)


def evaluate_case_record(case: dict[str, Any], run_output: dict[str, Any]) -> dict[str, Any]:
    """Compute per-case deterministic metrics for a single benchmark item."""
    res = run_output.get("result") or {}
    pred_status = str(res.get("compliance_status", "INSUFFICIENT_EVIDENCE"))
    gold_status = str(case["gold_status"])

    # Combine summary + detailed findings + amendment impact for keyword recall
    answer_blob = " ".join(
        [
            str(res.get("summary", "")),
            str(res.get("amendment_2026_impact", "")),
            str(res.get("limitations", "")),
            " ".join(str(s) for s in (res.get("cited_sections") or [])),
            " ".join(
                str(f.get("explanation", "")) + " " + str(f.get("gap_analysis", ""))
                for f in (res.get("detailed_findings") or [])
                if isinstance(f, dict)
            ),
        ]
    )

    kw_recall = compute_keyword_recall(answer_blob, case.get("required_keywords", []))
    prec, rec, f1 = compute_section_prf(
        res.get("cited_sections") or [],
        case.get("gold_sections") or [],
    )
    chunk_ids = run_output.get("kept_chunks") or run_output.get("retrieved_chunks") or []
    recall_at_5 = compute_recall_at_k(chunk_ids, case.get("gold_sections") or [], k=5)
    has_2026_in_ret = any("ACT_2026" in cid for cid in chunk_ids)

    guardrail = res.get("verification_guardrail") or {}
    quote_match = guardrail.get("quote_match_rate", None)
    invalid_cites = len(guardrail.get("invalid_chunk_ids") or [])

    metrics = run_output.get("metrics") or {}
    latency = float(metrics.get("wall_latency_seconds", metrics.get("latency_seconds", 0.0)))
    cost = float(metrics.get("total_estimated_cost_usd", metrics.get("estimated_cost_usd", 0.0)))
    tokens = int(
        metrics.get("total_prompt_tokens", metrics.get("prompt_tokens", 0))
        + metrics.get("total_completion_tokens", metrics.get("completion_tokens", 0))
    )

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "has_2026_amendment": bool(case.get("has_2026_amendment", False)),
        "gold_status": gold_status,
        "pred_status": pred_status,
        "status_correct": pred_status == gold_status,
        "keyword_recall": kw_recall,
        "section_precision": prec,
        "section_recall": rec,
        "section_f1": f1,
        "recall_at_5": recall_at_5,
        "retrieved_2026_act": has_2026_in_ret,
        "quote_match_rate": quote_match,
        "invalid_citations": invalid_cites,
        "latency_seconds": round(latency, 3),
        "cost_usd": round(cost, 6),
        "total_tokens": tokens,
    }


def aggregate_experiment_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case evaluation records into a pipeline-level summary dict."""
    if not records:
        return {}

    y_true = [r["gold_status"] for r in records]
    y_pred = [r["pred_status"] for r in records]
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    amend_cases = [r for r in records if r["has_2026_amendment"]]
    amend_recall = (
        sum(1 for r in amend_cases if r["retrieved_2026_act"]) / len(amend_cases)
        if amend_cases
        else 0.0
    )

    quote_rates = [r["quote_match_rate"] for r in records if r["quote_match_rate"] is not None]
    latencies = sorted(r["latency_seconds"] for r in records)
    p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))

    return {
        "cases": len(records),
        "status_accuracy": round(acc, 4),
        "status_macro_f1": round(macro_f1, 4),
        "keyword_recall": round(statistics.mean(r["keyword_recall"] for r in records), 4),
        "section_f1": round(statistics.mean(r["section_f1"] for r in records), 4),
        "recall_at_5": round(statistics.mean(r["recall_at_5"] for r in records), 4),
        "amendment_2026_recall": round(amend_recall, 4),
        "quote_match_rate": round(statistics.mean(quote_rates), 4) if quote_rates else None,
        "avg_latency_s": round(statistics.mean(latencies), 3),
        "p95_latency_s": round(latencies[p95_idx], 3),
        "avg_cost_usd": round(statistics.mean(r["cost_usd"] for r in records), 6),
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 6),
        "avg_tokens": round(statistics.mean(r["total_tokens"] for r in records), 1),
    }
