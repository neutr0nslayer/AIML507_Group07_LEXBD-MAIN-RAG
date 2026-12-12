from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from src.schemas import PolicyClause

_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Maternity Benefit": ("maternity", "pregnant", "pregnancy", "confinement", "delivery"),
    "Leave & Holidays": ("leave", "holiday", "festival", "casual", "sick", "annual", "earned"),
    "Working Hours & Overtime": ("working hour", "overtime", "shift", "weekly holiday", "rest"),
    "Wages & Benefits": ("wage", "salary", "bonus", "provident", "gratuity", "wppf", "pension"),
    "Termination & Lay-off": ("termination", "resignation", "retrenchment", "lay-off", "dismissal", "notice"),
    "Safety & Harassment": ("safety", "harassment", "violence", "complaint", "committee", "dangerous", "discrimination"),
}

_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*[\.\)]?\s+|Section\s+\d+|Article\s+\d+)(.{3,100})$", re.IGNORECASE)


def detect_policy_domain(text: str) -> str:
    low = text.lower()
    best_domain = "General"
    best_hits = 0
    for domain, kws in _DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_domain = domain
    return best_domain


def extract_policy_clauses_from_pdf(pdf_path: Path | bytes) -> list[PolicyClause]:
    """Extract page-referenced, domain-tagged PolicyClauses from an uploaded HR policy PDF."""
    doc = pymupdf.open(stream=pdf_path, filetype="pdf") if isinstance(pdf_path, bytes) else pymupdf.open(pdf_path)
    clauses: list[PolicyClause] = []
    cur_heading = "General Policy"
    cur_lines: list[str] = []
    cur_page = 1
    idx = 0

    def flush() -> None:
        nonlocal idx, cur_lines
        body = "\n".join(cur_lines).strip()
        if len(body) >= 30:
            idx += 1
            clauses.append(
                PolicyClause(
                    clause_id=f"CLAUSE_{idx:03d}",
                    heading=cur_heading,
                    text=body,
                    page_number=cur_page,
                    domain=detect_policy_domain(f"{cur_heading} {body}"),
                )
            )
        cur_lines = []

    for page_idx in range(len(doc)):
        pnum = page_idx + 1
        for raw in doc[page_idx].get_text("text").splitlines():
            line = raw.strip()
            if not line:
                continue
            if _HEADING_RE.match(line) and len(line) < 110:
                flush()
                cur_heading = line
                cur_page = pnum
                cur_lines = [line]
            else:
                if not cur_lines:
                    cur_page = pnum
                cur_lines.append(line)
    flush()
    doc.close()
    return clauses
