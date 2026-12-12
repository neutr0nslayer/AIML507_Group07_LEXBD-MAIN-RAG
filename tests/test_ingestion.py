from __future__ import annotations

from src.ingestion.amendment_linker import build_amendment_map, extract_amendment_targets
from src.ingestion.chunker import chunk_legal_sections
from src.ingestion.pdf_parser import bn_to_en_digits, has_valid_bangla_unicode
from src.schemas import RawLegalSection


def test_bn_to_en_digits():
    assert bn_to_en_digits("ধারা ১১৮") == "ধারা 118"
    assert bn_to_en_digits("৯৩") == "93"


def test_has_valid_bangla_unicode():
    assert has_valid_bangla_unicode("২০০৬ সনের ৪২ নং আইনের ধারা ১১৮ এর সংশোধন")
    assert not has_valid_bangla_unicode("evsjv‡`k †M‡RU AwZwi³ msL¨v")


def test_amendment_linker_and_rule_conflict():
    bla_118 = RawLegalSection(
        section_id="BLA_2006_SEC_118",
        doc_id="BLA_2006_UPTO_2018",
        act_name="Bangladesh Labour Act, 2006 (up to 2018)",
        effective_year=2018,
        language="en",
        chunk_type="section",
        section_number="118",
        section_title="Festival holidays",
        page_start=50,
        page_end=50,
        text_en="118. Festival holidays.- (1) Every worker shall be allowed in a calendar year eleven days of festival holiday with wages.",
    )
    blr_110 = RawLegalSection(
        section_id="BLR_2015_RULE_110",
        doc_id="BLR_2015",
        act_name="Bangladesh Labour Rules, 2015",
        effective_year=2015,
        language="en",
        chunk_type="rule",
        section_number="110",
        section_title="Festival holidays",
        page_start=45,
        page_end=45,
        text_en="110. Festival holidays: Under section 118, every worker gets eleven festival holidays.",
        referenced_bla_sections=["118"],
    )
    act_28 = RawLegalSection(
        section_id="ACT_2026_SEC_28",
        doc_id="BLA_AMEND_2026",
        act_name="Bangladesh Labour (Amendment) Act, 2026 (Act No. 43 of 2026)",
        effective_year=2026,
        language="bn_en_bilingual",
        chunk_type="amendment",
        section_number="28",
        section_title="২০০৬ সনের ৪২ নং আইনের ধারা ১১৮ এর সংশোধন",
        page_start=15,
        page_end=15,
        text_en="28. Amendment of section 118: For 'eleven' substitute 'thirteen'.",
        text_bn="২৮। ২০০৬ সনের ৪২ নং আইনের ধারা ১১৮ এর সংশোধন।",
        margin_note_bn="২০০৬ সনের ৪২ নং আইনের ধারা ১১৮ এর সংশোধন",
    )

    refs = extract_amendment_targets(act_28)
    assert len(refs) == 1
    assert refs[0].target_bla_section == "118"
    assert refs[0].operation == "AMENDED"

    amap = build_amendment_map([bla_118], [blr_110], [act_28])
    assert "BLA_2006_SEC_118" in amap["bla_to_2026"]
    assert "BLR_2015_RULE_110" in amap["conflicting_blr_rules"]

    chunks = chunk_legal_sections([bla_118, blr_110, act_28], amendment_map=amap)
    by_parent = {c.parent_section_id: c for c in chunks}
    assert len(by_parent["BLA_2006_SEC_118"].amended_by) == 1
    assert by_parent["BLR_2015_RULE_110"].conflicts_with_2026 is True
    assert by_parent["ACT_2026_SEC_28"].supersedes == ["BLA_2006_SEC_118"]
