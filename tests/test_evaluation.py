from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.metrics import (
    aggregate_experiment_metrics,
    compute_keyword_recall,
    compute_section_prf,
)
from src.pipelines.policy_processor import extract_policy_clauses_from_pdf


def test_gold_benchmark_integrity():
    path = Path("data/eval_benchmark/eval_benchmark.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data) == 48
    ids = [c["case_id"] for c in data]
    assert len(ids) == len(set(ids))
    for c in data:
        assert c["required_keywords"], f"{c['case_id']} missing required_keywords"
        assert c["gold_status"] in {
            "COMPLIANT",
            "NON_COMPLIANT",
            "PARTIALLY_COMPLIANT",
            "AMBIGUOUS_POLICY",
            "INSUFFICIENT_EVIDENCE",
        }


def test_keyword_recall_and_section_prf():
    assert compute_keyword_recall("Act 2026 grants 13 festival holidays under Sec 118", ["13", "118", "2026"]) == 1.0
    assert compute_keyword_recall("Only 11 days", ["13", "118"]) == 0.0
    p, r, f1 = compute_section_prf(
        ["BLA 2006 Section 118(1)", "BLR 2015 Rule 110"],
        ["BLA 2006 Section 118", "BLR 2015 Rule 110"],
    )
    assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_sample_policy_pdf_extraction():
    pdf = Path("data/sample_policies/sample_rmg_hr_policy.pdf")
    clauses = extract_policy_clauses_from_pdf(pdf)
    assert len(clauses) >= 5
    assert any(c.domain == "Maternity Benefit" for c in clauses)


def test_aggregate_metrics():
    recs = [
        {
            "gold_status": "NON_COMPLIANT",
            "pred_status": "NON_COMPLIANT",
            "has_2026_amendment": True,
            "retrieved_2026_act": True,
            "keyword_recall": 1.0,
            "section_f1": 0.8,
            "recall_at_5": 1.0,
            "quote_match_rate": 1.0,
            "latency_seconds": 5.0,
            "cost_usd": 0.004,
            "total_tokens": 5000,
        }
    ]
    agg = aggregate_experiment_metrics(recs)
    assert agg["status_accuracy"] == 1.0
    assert agg["amendment_2026_recall"] == 1.0
