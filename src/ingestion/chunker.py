from __future__ import annotations

import logging
import re
from typing import Any

import tiktoken

from src.schemas import AmendmentReference, LegalChunk, RawLegalSection

logger = logging.getLogger(__name__)

_ENC = tiktoken.get_encoding("cl100k_base")
_SUBSEC_SPLIT_RE = re.compile(
    r"(?=(?:^|\n)\s*(?:\(\d+[A-Za-z]?\)|Provided\s+that|Explanation\b))",
    re.IGNORECASE,
)


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text or ""))


def _split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split a long statutory section along subsection/paragraph boundaries with token overlap."""
    if count_tokens(text) <= max_tokens:
        return [text]

    # First try splitting by subsection / proviso / explanation boundaries
    parts = [p.strip() for p in _SUBSEC_SPLIT_RE.split(text) if p and p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in text.split("\n") if p.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_toks = 0

    for part in parts:
        part_toks = count_tokens(part)
        if part_toks > max_tokens:
            # Hard token-window fallback for unusually long single paragraphs
            if current:
                chunks.append("\n".join(current))
                current = []
                current_toks = 0
            tokens = _ENC.encode(part)
            step = max(1, max_tokens - overlap_tokens)
            for start in range(0, len(tokens), step):
                window = _ENC.decode(tokens[start : start + max_tokens]).strip()
                if window:
                    chunks.append(window)
            continue

        if current_toks + part_toks > max_tokens and current:
            chunks.append("\n".join(current))
            # Keep trailing overlap lines up to overlap_tokens
            overlap_buf: list[str] = []
            overlap_sum = 0
            for prev in reversed(current):
                t = count_tokens(prev)
                if overlap_sum + t <= overlap_tokens:
                    overlap_buf.insert(0, prev)
                    overlap_sum += t
                else:
                    break
            current = overlap_buf + [part]
            current_toks = overlap_sum + part_toks
        else:
            current.append(part)
            current_toks += part_toks

    if current:
        chunks.append("\n".join(current))
    return chunks


def chunk_legal_sections(
    sections: list[RawLegalSection],
    amendment_map: dict[str, Any],
    max_tokens: int = 600,
    overlap_tokens: int = 60,
) -> list[LegalChunk]:
    """Convert RawLegalSections into hierarchy-aware LegalChunks linked to parents & amendments."""
    bla_to_2026 = amendment_map.get("bla_to_2026", {})
    act_2026_to_bla = amendment_map.get("act_2026_to_bla", {})
    bla_to_blr = amendment_map.get("bla_to_blr_rules", {})
    conflicting_rules = amendment_map.get("conflicting_blr_rules", {})

    all_chunks: list[LegalChunk] = []
    seen_chunk_ids: set[str] = set()

    for sec in sections:
        primary_text = sec.text_en or sec.text_bn or ""
        if not primary_text.strip():
            continue

        amended_by_refs = [
            AmendmentReference(**r) for r in bla_to_2026.get(sec.section_id, [])
        ]
        supersedes = act_2026_to_bla.get(sec.section_id, [])
        related_rules = bla_to_blr.get(sec.section_id, [])
        conflicts_2026 = sec.section_id in conflicting_rules

        pieces = _split_long_text(primary_text, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        for idx, piece in enumerate(pieces, start=1):
            sub_m = re.match(r"^\s*(\(\d+[A-Za-z]?\))", piece)
            subsection = sub_m.group(1) if sub_m else ""
            cid = f"{sec.section_id}_C{idx}"
            suffix = 2
            while cid in seen_chunk_ids:
                cid = f"{sec.section_id}_C{idx}_D{suffix}"
                suffix += 1
            seen_chunk_ids.add(cid)
            all_chunks.append(
                LegalChunk(
                    chunk_id=cid,
                    parent_section_id=sec.section_id,
                    doc_id=sec.doc_id,
                    act_name=sec.act_name,
                    effective_year=sec.effective_year,
                    language=sec.language,
                    chunk_type=sec.chunk_type,
                    chapter_number=sec.chapter_number,
                    chapter_title=sec.chapter_title,
                    section_number=sec.section_number,
                    section_title=sec.section_title,
                    subsection=subsection,
                    page_start=sec.page_start,
                    page_end=sec.page_end,
                    text_en=piece if sec.text_en else "",
                    text_bn=sec.text_bn if idx == 1 else None,
                    amended_by=amended_by_refs,
                    supersedes=supersedes,
                    related_rules=related_rules,
                    conflicts_with_2026=conflicts_2026,
                    token_count=count_tokens(piece),
                )
            )

    logger.info("Created %d hierarchy-aware chunks from %d sections", len(all_chunks), len(sections))
    return all_chunks
