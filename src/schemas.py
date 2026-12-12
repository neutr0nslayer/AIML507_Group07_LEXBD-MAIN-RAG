from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


DocId = Literal["BLA_2006_UPTO_2018", "BLR_2015", "BLA_AMEND_2026"]
LanguageCode = Literal["en", "bn_en_bilingual"]
ChunkType = Literal["section", "rule", "schedule", "form_stub", "amendment"]
AmendmentOp = Literal["AMENDED", "REPLACED", "REPEALED", "INSERTED", "GENERAL"]
ComplianceStatus = Literal[
    "COMPLIANT",
    "NON_COMPLIANT",
    "PARTIALLY_COMPLIANT",
    "AMBIGUOUS_POLICY",
    "INSUFFICIENT_EVIDENCE",
]
SeverityLevel = Literal["HIGH", "MEDIUM", "LOW", "N/A"]


class AmendmentReference(BaseModel):
    amendment_section_id: str
    amendment_section_number: str
    operation: AmendmentOp
    target_bla_section: str
    margin_note_bn: str = ""


class RawLegalSection(BaseModel):
    section_id: str
    doc_id: DocId
    act_name: str
    effective_year: int
    language: LanguageCode
    chunk_type: ChunkType
    chapter_number: str = ""
    chapter_title: str = ""
    section_number: str
    section_title: str = ""
    page_start: int
    page_end: int
    text_en: str = ""
    text_bn: str | None = None
    margin_note_bn: str | None = None
    referenced_bla_sections: list[str] = Field(default_factory=list)


class LegalChunk(BaseModel):
    chunk_id: str
    parent_section_id: str
    doc_id: DocId
    act_name: str
    effective_year: int
    language: LanguageCode
    chunk_type: ChunkType
    chapter_number: str = ""
    chapter_title: str = ""
    section_number: str
    section_title: str = ""
    subsection: str = ""
    page_start: int
    page_end: int
    text_en: str
    text_bn: str | None = None
    amended_by: list[AmendmentReference] = Field(default_factory=list)
    supersedes: list[str] = Field(default_factory=list)
    related_rules: list[str] = Field(default_factory=list)
    conflicts_with_2026: bool = False
    token_count: int = 0


class PolicyClause(BaseModel):
    clause_id: str
    heading: str = ""
    text: str
    page_number: int
    domain: str = "General"


class ScoredPassage(BaseModel):
    chunk: LegalChunk
    rrf_score: float = 0.0
    relevance_score: float = 0.0
    kept: bool = True
    temporal_tags: list[str] = Field(default_factory=list)
    rationale: str = ""
