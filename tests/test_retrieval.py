from __future__ import annotations

from src.retrieval.bm25_retriever import BM25Retriever, tokenize_bilingual
from src.schemas import LegalChunk


def test_tokenize_bilingual():
    toks = tokenize_bilingual("Section 118 festival holidays ধারা ১১৮")
    assert "section" in toks
    assert "118" in toks
    assert "ধারা" in toks


def test_bm25_search_finds_exact_section():
    chunks = [
        LegalChunk(
            chunk_id="BLA_2006_SEC_118_C1",
            parent_section_id="BLA_2006_SEC_118",
            doc_id="BLA_2006_UPTO_2018",
            act_name="Bangladesh Labour Act, 2006 (up to 2018)",
            effective_year=2018,
            language="en",
            chunk_type="section",
            section_number="118",
            section_title="Festival holidays",
            page_start=50,
            page_end=50,
            text_en="Every worker shall be allowed eleven days of festival holiday with wages.",
        ),
        LegalChunk(
            chunk_id="BLA_2006_SEC_46_C1",
            parent_section_id="BLA_2006_SEC_46",
            doc_id="BLA_2006_UPTO_2018",
            act_name="Bangladesh Labour Act, 2006 (up to 2018)",
            effective_year=2018,
            language="en",
            chunk_type="section",
            section_number="46",
            section_title="Right to, and liability for, payment of maternity benefit",
            page_start=20,
            page_end=20,
            text_en="Every woman employed in an establishment shall be entitled to maternity benefit.",
        ),
        LegalChunk(
            chunk_id="BLA_2006_SEC_100_C1",
            parent_section_id="BLA_2006_SEC_100",
            doc_id="BLA_2006_UPTO_2018",
            act_name="Bangladesh Labour Act, 2006 (up to 2018)",
            effective_year=2018,
            language="en",
            chunk_type="section",
            section_number="100",
            section_title="Daily hours",
            page_start=40,
            page_end=40,
            text_en="No adult worker shall ordinarily be required to work more than eight hours in any day.",
        ),
    ]
    bm25 = BM25Retriever.build(chunks)
    hits = bm25.search("festival holidays section 118", top_k=2)
    assert len(hits) >= 1
    assert hits[0][0].chunk_id == "BLA_2006_SEC_118_C1"
