from __future__ import annotations

from src.agents.evidence_verifier import verify_citations_programmatically
from src.pipelines.policy_processor import detect_policy_domain
from src.retrieval.adaptive_filter import _extract_yes_no_logprob_diff
from src.schemas import LegalChunk, ScoredPassage


def test_logprob_diff_extraction():
    lp = [{"token": "Yes", "logprob": -0.05, "top": {"Yes": -0.05, "No": -3.10}}]
    diff = _extract_yes_no_logprob_diff(lp, "Yes")
    assert diff is not None
    assert round(diff, 2) == 3.05


def test_programmatic_citation_guardrail():
    ch = LegalChunk(
        chunk_id="ACT_2026_SEC_28_C1",
        parent_section_id="ACT_2026_SEC_28",
        doc_id="BLA_AMEND_2026",
        act_name="Bangladesh Labour (Amendment) Act, 2026",
        effective_year=2026,
        language="bn_en_bilingual",
        chunk_type="amendment",
        section_number="28",
        section_title="Amendment of section 118",
        page_start=15,
        page_end=15,
        text_en="In section 118(1), for eleven days substitute thirteen days of festival holiday.",
    )
    passages = [ScoredPassage(chunk=ch)]
    report = {
        "cited_chunk_ids": ["ACT_2026_SEC_28_C1", "FAKE_CHUNK_999"],
        "supporting_quotes": [
            {"chunk_id": "ACT_2026_SEC_28_C1", "quote": "for eleven days substitute thirteen days"},
            {"chunk_id": "ACT_2026_SEC_28_C1", "quote": "completely fabricated quote text"},
        ],
    }
    checked = verify_citations_programmatically(report, passages)
    g = checked["verification_guardrail"]
    assert checked["cited_chunk_ids"] == ["ACT_2026_SEC_28_C1"]
    assert g["invalid_chunk_ids"] == ["FAKE_CHUNK_999"]
    assert g["quote_match_rate"] == 0.5
    assert g["passed"] is False


def test_detect_policy_domain():
    assert detect_policy_domain("Maternity leave shall be 112 days") == "Maternity Benefit"
    assert detect_policy_domain("11 paid festival holidays per year") == "Leave & Holidays"
