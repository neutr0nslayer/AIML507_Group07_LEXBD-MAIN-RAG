from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.ingestion.pdf_parser import bn_to_en_digits
from src.schemas import AmendmentOp, AmendmentReference, RawLegalSection

logger = logging.getLogger(__name__)

# Matches Bangla margin notes like: "২০০৬ সনের ৪২ নং আইনের ধারা ১১৮ এর সংশোধন"
#SUPER
_BN_TARGET_SEC_RE = re.compile(r"ধারা\s+([০-৯0-9]+[ক-হA-Za-z]?)")
#FALLBACK
_EN_TARGET_SEC_RE = re.compile(r"\bsection\s+(\d+[A-Z]?)\b", re.IGNORECASE)


def _detect_operation(note: str) -> AmendmentOp:
    if any(k in note for k in ("প্রতিস্থাপন", "Substitution", "substitute", "replaced")):
        return "REPLACED"
    if any(k in note for k in ("বিলুপ্তি", "রহিত", "Omission", "Repeal", "repeal")):
        return "REPEALED"
    if any(k in note for k in ("সন্নিবেশ", "Insertion", "insert")):
        return "INSERTED"
    if any(k in note for k in ("সংশোধন", "Amendment", "amend")):
        return "AMENDED"
    return "GENERAL"


def extract_amendment_targets(sec: RawLegalSection) -> list[AmendmentReference]:
    """Deterministically extract target BLA 2006 section(s) and operation from an Act 2026 section."""
    note = sec.margin_note_bn or ""
    search_text = note or (sec.text_bn or "")[:300] or sec.text_en[:300]
    op = _detect_operation(search_text)

    targets: list[str] = []
    for m in _BN_TARGET_SEC_RE.finditer(search_text):
        sec_num = bn_to_en_digits(m.group(1)).upper()
        if sec_num not in targets:
            targets.append(sec_num)

    if not targets and sec.text_en:
        for m in _EN_TARGET_SEC_RE.finditer(sec.text_en[:300]):
            sec_num = m.group(1).upper()
            if sec_num not in targets:
                targets.append(sec_num)

    return [
        AmendmentReference(
            amendment_section_id=sec.section_id,
            amendment_section_number=sec.section_number,
            operation=op,
            target_bla_section=t,
            margin_note_bn=note,
        )
        for t in targets
    ]


def build_amendment_map(
    bla_sections: list[RawLegalSection],
    blr_sections: list[RawLegalSection],
    act_2026_sections: list[RawLegalSection],
) -> dict[str, Any]:
    """
    Build deterministic bidirectional links:
      - bla_to_2026: BLA_2006_SEC_<N> -> list[AmendmentReference dict]
      - act_2026_to_bla: ACT_2026_SEC_<M> -> list[BLA_2006_SEC_<N>]
      - bla_to_blr_rules: BLA_2006_SEC_<N> -> list[BLR_2015_RULE_<R>]
      - conflicting_blr_rules: BLR_2015_RULE_<R> -> list[ACT_2026_SEC_<M>]
    """
    valid_bla_ids = {s.section_id for s in bla_sections}

    bla_to_2026: dict[str, list[dict[str, Any]]] = {}
    act_2026_to_bla: dict[str, list[str]] = {}

    for amend_sec in act_2026_sections:
        refs = extract_amendment_targets(amend_sec)
        for ref in refs:
            bla_id = f"BLA_2006_SEC_{ref.target_bla_section}"
            bla_to_2026.setdefault(bla_id, []).append(ref.model_dump())
            act_2026_to_bla.setdefault(amend_sec.section_id, []).append(bla_id)

    bla_to_blr_rules: dict[str, list[str]] = {}
    conflicting_blr_rules: dict[str, list[str]] = {}

    for rule in blr_sections:
        if rule.chunk_type != "rule":
            continue
        for ref_sec in rule.referenced_bla_sections:
            bla_id = f"BLA_2006_SEC_{ref_sec.upper()}"
            if bla_id in valid_bla_ids:
                bla_to_blr_rules.setdefault(bla_id, [])
                if rule.section_id not in bla_to_blr_rules[bla_id]:
                    bla_to_blr_rules[bla_id].append(rule.section_id)
                if bla_id in bla_to_2026:
                    amend_ids = [r["amendment_section_id"] for r in bla_to_2026[bla_id]]
                    conflicting_blr_rules.setdefault(rule.section_id, [])
                    for aid in amend_ids:
                        if aid not in conflicting_blr_rules[rule.section_id]:
                            conflicting_blr_rules[rule.section_id].append(aid)

    amendment_map = {
        "bla_to_2026": bla_to_2026,
        "act_2026_to_bla": act_2026_to_bla,
        "bla_to_blr_rules": bla_to_blr_rules,
        "conflicting_blr_rules": conflicting_blr_rules,
        "stats": {
            "bla_sections_amended_by_2026": len(bla_to_2026),
            "act_2026_linked_sections": len(act_2026_to_bla),
            "bla_sections_with_blr_rules": len(bla_to_blr_rules),
            "blr_rules_conflicting_with_2026": len(conflicting_blr_rules),
        },
    }
    logger.info("Built amendment_map: %s", amendment_map["stats"])
    return amendment_map


def save_amendment_map(amendment_map: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(amendment_map, f, ensure_ascii=False, indent=2)
