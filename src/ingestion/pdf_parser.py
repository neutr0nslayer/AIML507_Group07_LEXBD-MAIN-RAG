from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pymupdf

from src.schemas import RawLegalSection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def bn_to_en_digits(text: str) -> str:
    return text.translate(BN_DIGITS)


def has_valid_bangla_unicode(text: str, min_ratio: float = 0.15) -> bool:
    """Return True if text contains a healthy proportion of Unicode Bangla characters."""
    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return False
    bn_chars = len(re.findall(r"[\u0980-\u09FF]", non_space))
    return (bn_chars / len(non_space)) >= min_ratio


def extract_referenced_bla_sections(text: str) -> list[str]:
    """Extract BLA 2006 section numbers referenced inside a BLR 2015 rule or form."""
    matches = re.findall(r"\b[Ss]ections?\s+(\d+[A-Z]?)\b", text)
    seen: list[str] = []
    for m in matches:
        if m not in seen:
            seen.append(m)
    return seen


# ---------------------------------------------------------------------------
# 1. Bangladesh Labour Act, 2006 (Consolidated up to 2018) [English]
# ---------------------------------------------------------------------------

_BLA_CHAPTER_RE = re.compile(r"^\s*CHAPTER\s+([IVXLC]+)\s*$", re.IGNORECASE)
_BLA_SECTION_RE = re.compile(r"^\s*(\d+[A-Z]?)\.\s+([A-Z][^\n]{2,140}?)(?:\.-|—|:|\.)\s*(.*)$")
_BLA_SCHEDULE_RE = re.compile(
    r"^\s*(FIRST|SECOND|THIRD|FOURTH|FIFTH)\s+SCHEDULE\b", re.IGNORECASE
)


def _clean_bla_page(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "Bangladesh Labour Act, 2006":
            continue
        if re.fullmatch(r"\d{1,3}", line):
            continue
        lines.append(line)
    return lines


def parse_bla_2006(pdf_path: Path) -> list[RawLegalSection]:
    """Parse Bangladesh Labour Act, 2006 (consolidated up to 2018) into sections & schedules."""
    doc = pymupdf.open(pdf_path)
    sections: list[RawLegalSection] = []

    current_chapter_num = ""
    current_chapter_title = ""
    pending_chapter_title = False
    in_schedules = False

    cur_sec_num: str | None = None
    cur_sec_title = ""
    cur_chunk_type: str = "section"
    cur_page_start = 1
    cur_page_end = 1
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_sec_num, cur_sec_title, cur_lines
        if cur_sec_num is None:
            return
        body = "\n".join(cur_lines).strip()
        if not body:
            return
        prefix = "BLA_2006_SCH_" if cur_chunk_type == "schedule" else "BLA_2006_SEC_"
        sections.append(
            RawLegalSection(
                section_id=f"{prefix}{cur_sec_num}",
                doc_id="BLA_2006_UPTO_2018",
                act_name="Bangladesh Labour Act, 2006 (up to 2018)",
                effective_year=2018,
                language="en",
                chunk_type="schedule" if cur_chunk_type == "schedule" else "section",
                chapter_number=current_chapter_num,
                chapter_title=current_chapter_title,
                section_number=cur_sec_num,
                section_title=cur_sec_title,
                page_start=cur_page_start,
                page_end=cur_page_end,
                text_en=body,
            )
        )
        cur_sec_num = None
        cur_sec_title = ""
        cur_lines = []

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        lines = _clean_bla_page(doc[page_idx].get_text("text"))
        for line in lines:
            chap_m = _BLA_CHAPTER_RE.match(line)
            if chap_m:
                current_chapter_num = chap_m.group(1).upper()
                pending_chapter_title = True
                continue

            if pending_chapter_title:
                current_chapter_title = line
                pending_chapter_title = False
                continue

            sch_m = _BLA_SCHEDULE_RE.match(line)
            if sch_m and page_num >= 125:
                flush()
                in_schedules = True
                cur_chunk_type = "schedule"
                cur_sec_num = sch_m.group(1).upper()
                cur_sec_title = line
                cur_page_start = page_num
                cur_page_end = page_num
                cur_lines = [line]
                continue

            if not in_schedules:
                sec_m = _BLA_SECTION_RE.match(line)
                if sec_m:
                    num_candidate = sec_m.group(1)
                    # Guard against numbered list items inside schedules or huge numbers
                    num_int = int(re.match(r"\d+", num_candidate).group(0))
                    if 1 <= num_int <= 360:
                        flush()
                        cur_chunk_type = "section"
                        cur_sec_num = num_candidate
                        cur_sec_title = sec_m.group(2).strip()
                        cur_page_start = page_num
                        cur_page_end = page_num
                        cur_lines = [line]
                        continue

            if cur_sec_num is not None:
                cur_page_end = page_num
                cur_lines.append(line)

    flush()
    doc.close()
    logger.info("Parsed BLA 2006: %d sections/schedules", len(sections))
    return sections


# ---------------------------------------------------------------------------
# 2. Bangladesh Labour Rules, 2015 [English] + Forms Filter
# ---------------------------------------------------------------------------

_BLR_HEADER_RE = re.compile(
    r"^(?:\d{4}\s+)?Bangladesh Gazette,.*September 15,\s*2015(?:\s+\d{4})?$",
    re.IGNORECASE,
)
_BLR_CHAPTER_RE = re.compile(
    r"^(?:(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|"
    r"Eleventh|Twelfth|Thirteenth|Fourteenth|Fifteenth|Sixteenth|Seventeenth|"
    r"Eighteenth|Nineteenth|Twentieth|Twenty-First)\s+Chapter|"
    r"Chapter\s+(?:[IVXLC]+|\d+|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|"
    r"Eleven|Twelve|Thirteen|Fourteen|Fifteen|Sixteen|Seventeen|Eighteen|Nineteen|Twenty))$",
    re.IGNORECASE,
)
_BLR_RULE_RE = re.compile(r"^(\d+[A-Z]?)[\.\)]\s+([A-Z][^\n]{2,140}?)(?::|—|-|\.)\s*(.*)$")
_BLR_FORM_RE = re.compile(r"^Form[\s\-]+(\d+[A-Z]?)\b", re.IGNORECASE)
_BLR_SCHEDULE_RE = re.compile(r"^Schedule[\s\-]+(\d+|[IVX]+)\b", re.IGNORECASE)


def _clean_blr_page(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _BLR_HEADER_RE.match(line):
            continue
        if re.fullmatch(r"\d{4}", line):
            continue
        if re.fullmatch(r"[-_=]{5,}", line):
            continue
        lines.append(line)
    return lines


def parse_blr_2015(pdf_path: Path) -> list[RawLegalSection]:
    """Parse BLR 2015 Rules (1-367), Schedules (1-7), and compress blank Forms (1-81) into stubs."""
    doc = pymupdf.open(pdf_path)
    items: list[RawLegalSection] = []

    current_chapter_num = ""
    current_chapter_title = ""
    pending_chapter_title = False
    mode = "rules"  # "rules" | "schedules" | "forms"

    cur_id_num: str | None = None
    cur_title = ""
    cur_type = "rule"
    cur_page_start = 1
    cur_page_end = 1
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_id_num, cur_title, cur_lines
        if cur_id_num is None:
            return
        if cur_type == "form_stub":
            # Keep only compact metadata stub (header + section/rule reference + title)
            header_lines = [ln for ln in cur_lines[:6] if not re.fullmatch(r"[._\-\s]{5,}", ln)]
            body = " | ".join(header_lines).strip()
            sec_id = f"BLR_2015_FORM_{cur_id_num}"
        elif cur_type == "schedule":
            body = "\n".join(cur_lines).strip()
            sec_id = f"BLR_2015_SCH_{cur_id_num}"
        else:
            body = "\n".join(cur_lines).strip()
            sec_id = f"BLR_2015_RULE_{cur_id_num}"

        if not body:
            cur_id_num = None
            cur_lines = []
            return

        items.append(
            RawLegalSection(
                section_id=sec_id,
                doc_id="BLR_2015",
                act_name="Bangladesh Labour Rules, 2015",
                effective_year=2015,
                language="en",
                chunk_type=cur_type,  # type: ignore[arg-type]
                chapter_number=current_chapter_num,
                chapter_title=current_chapter_title,
                section_number=cur_id_num,
                section_title=cur_title,
                page_start=cur_page_start,
                page_end=cur_page_end,
                text_en=body,
                referenced_bla_sections=extract_referenced_bla_sections(body),
            )
        )
        cur_id_num = None
        cur_title = ""
        cur_lines = []

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        lines = _clean_blr_page(doc[page_idx].get_text("text"))

        for line in lines:
            # Transition to Forms around page 195+
            form_m = _BLR_FORM_RE.match(line)
            if form_m and page_num >= 190:
                flush()
                mode = "forms"
                cur_type = "form_stub"
                cur_id_num = form_m.group(1)
                cur_title = line
                cur_page_start = page_num
                cur_page_end = page_num
                cur_lines = [line]
                continue

            # Transition to Schedules around page 154-195
            sch_m = _BLR_SCHEDULE_RE.match(line)
            if sch_m and 154 <= page_num < 195:
                flush()
                mode = "schedules"
                cur_type = "schedule"
                cur_id_num = sch_m.group(1)
                cur_title = line
                cur_page_start = page_num
                cur_page_end = page_num
                cur_lines = [line]
                continue

            if mode == "rules":
                if _BLR_CHAPTER_RE.match(line):
                    current_chapter_num = line
                    pending_chapter_title = True
                    continue
                if pending_chapter_title:
                    current_chapter_title = line
                    pending_chapter_title = False
                    continue

                rule_m = _BLR_RULE_RE.match(line)
                if rule_m:
                    num_candidate = rule_m.group(1)
                    num_int = int(re.match(r"\d+", num_candidate).group(0))
                    if 1 <= num_int <= 370:
                        flush()
                        cur_type = "rule"
                        cur_id_num = num_candidate
                        cur_title = rule_m.group(2).strip()
                        cur_page_start = page_num
                        cur_page_end = page_num
                        cur_lines = [line]
                        continue

            if cur_id_num is not None:
                cur_page_end = page_num
                cur_lines.append(line)

    flush()
    doc.close()
    logger.info("Parsed BLR 2015: %d total items (rules + schedules + form stubs)", len(items))
    return items


# ---------------------------------------------------------------------------
# 3. Bangladesh Labour (Amendment) Act, 2026 [Bangla]
# ---------------------------------------------------------------------------

_BN_SECTION_RE = re.compile(
    r"^\s*([০-৯0-9]{1,3})(?:\s*[।/|]\s*|[1lI]\s+|\s+(?=২০০৬\s+সনের))(.*)$"
)
_BN_MARGIN_RE = re.compile(r"(২০০৬\s+সনের\s+[০-৯0-9]{2}\s+নং\s+আইনের\s+[^\n।/|]+)")


def parse_act_2026(
    pdf_path: Path,
    cached_pages_path: Path | None = None,
) -> list[RawLegalSection]:
    """
    Parse Bangladesh Labour (Amendment) Act, 2026 (Act No. 43 of 2026).

    If the PDF uses legacy/custom-encoded Bangla fonts without a ToUnicode CMap,
    this loader reads clean Unicode pages from `cached_pages_path` (JSONL with
    `{"page": int, "text_bn": str}`) if available; otherwise logs a clear warning
    so garbled font bytes are never indexed.
    """
    pages: list[tuple[int, str]] = []

    if cached_pages_path and cached_pages_path.exists():
        logger.info("Loading cached Unicode Bangla pages from %s", cached_pages_path)
        with cached_pages_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    pages.append((int(rec["page"]), str(rec["text_bn"])))
    else:
        doc = pymupdf.open(pdf_path)
        sample_text = "\n".join(doc[i].get_text("text") for i in range(min(5, len(doc))))
        if not has_valid_bangla_unicode(sample_text):
            doc.close()
            logger.warning(
                "Act 2026 PDF (%s) uses legacy/custom Bangla font encoding without a "
                "Unicode CMap. Skipping raw garbled text extraction. Provide OCR/Unicode "
                "pages at %s to parse Act 2026 cleanly.",
                pdf_path.name,
                cached_pages_path or "data/processed/act_2026_raw_pages.jsonl",
            )
            return []
        for idx in range(len(doc)):
            pages.append((idx + 1, doc[idx].get_text("text")))
        doc.close()

    sections: list[RawLegalSection] = []
    seen_ids: dict[str, int] = {}
    cur_sec_num: str | None = None
    cur_page_start = 1
    cur_page_end = 1
    cur_lines: list[str] = []
    cur_margin = ""

    def flush() -> None:
        nonlocal cur_sec_num, cur_lines, cur_margin
        if cur_sec_num is None:
            return
        body_bn = "\n".join(cur_lines).strip()
        if not body_bn:
            return
        base_id = f"ACT_2026_SEC_{cur_sec_num}"
        count = seen_ids.get(base_id, 0) + 1
        seen_ids[base_id] = count
        unique_id = base_id if count == 1 else f"{base_id}_P{cur_page_start}_{count}"
        sections.append(
            RawLegalSection(
                section_id=unique_id,
                doc_id="BLA_AMEND_2026",
                act_name="Bangladesh Labour (Amendment) Act, 2026 (Act No. 43 of 2026)",
                effective_year=2026,
                language="bn_en_bilingual",
                chunk_type="amendment",
                section_number=cur_sec_num,
                section_title=cur_margin or f"Section {cur_sec_num}",
                page_start=cur_page_start,
                page_end=cur_page_end,
                text_en="",
                text_bn=body_bn,
                margin_note_bn=cur_margin or None,
            )
        )
        cur_sec_num = None
        cur_lines = []
        cur_margin = ""

    for page_num, text in pages:
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            sec_m = _BN_SECTION_RE.match(line)
            if sec_m:
                num_en = bn_to_en_digits(sec_m.group(1))
                if 1 <= int(num_en) <= 95:
                    flush()
                    cur_sec_num = num_en
                    cur_page_start = page_num
                    cur_page_end = page_num
                    cur_lines = [line]
                    margin_m = _BN_MARGIN_RE.search(line)
                    cur_margin = margin_m.group(1).strip() if margin_m else ""
                    continue
            if cur_sec_num is not None:
                cur_page_end = page_num
                cur_lines.append(line)
                if not cur_margin:
                    margin_m = _BN_MARGIN_RE.search(line)
                    if margin_m:
                        cur_margin = margin_m.group(1).strip()

    flush()
    logger.info("Parsed Act 2026: %d sections", len(sections))
    return sections
