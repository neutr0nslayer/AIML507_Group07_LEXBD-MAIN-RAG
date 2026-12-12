from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from src.config import Settings, get_settings
from src.ingestion.amendment_linker import build_amendment_map, save_amendment_map
from src.ingestion.bilingual_normalizer import normalize_act_2026_bilingual
from src.ingestion.chunker import chunk_legal_sections
from src.ingestion.pdf_parser import parse_act_2026, parse_bla_2006, parse_blr_2015
from src.schemas import LegalChunk, RawLegalSection

logger = logging.getLogger(__name__)


def run_ingestion(
    settings: Settings,
    skip_translation: bool = False,
) -> dict[str, Any]:
    """Run full Phase 1 offline ingestion: parse -> bilingual normalize -> link -> chunk -> QC."""
    law_dir = settings.resolve_path(settings.paths.law_dir)
    processed_dir = settings.resolve_path(settings.paths.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    bla_pdf = law_dir / settings.corpus.bla_2006_pdf
    blr_pdf = law_dir / settings.corpus.blr_2015_pdf
    act_2026_pdf = law_dir / settings.corpus.amendment_2026_pdf

    bla_sections = parse_bla_2006(bla_pdf)
    blr_sections = parse_blr_2015(blr_pdf)
    act_2026_raw_pages = processed_dir / "act_2026_raw_pages.jsonl"
    act_2026_sections = parse_act_2026(act_2026_pdf, cached_pages_path=act_2026_raw_pages)

    bilingual_cache = processed_dir / "act_2026_bilingual.jsonl"
    act_2026_sections = normalize_act_2026_bilingual(
        act_2026_sections,
        settings=settings,
        cache_path=bilingual_cache,
        skip_api=skip_translation,
    )

    amendment_map = build_amendment_map(bla_sections, blr_sections, act_2026_sections)
    save_amendment_map(amendment_map, processed_dir / "amendment_map.json")

    all_sections: list[RawLegalSection] = bla_sections + blr_sections + act_2026_sections
    chunks: list[LegalChunk] = chunk_legal_sections(
        all_sections,
        amendment_map=amendment_map,
        max_tokens=settings.chunking.max_tokens,
        overlap_tokens=settings.chunking.overlap_tokens,
    )

    # Save parent sections store
    parent_store = {s.section_id: s.model_dump() for s in all_sections}
    with (processed_dir / "parent_sections.json").open("w", encoding="utf-8") as f:
        json.dump(parent_store, f, ensure_ascii=False, indent=2)

    # Save clean chunks JSONL
    with (processed_dir / "corpus_clean.jsonl").open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(ch.model_dump_json() + "\n")

    # Build QC report
    qc_report = {
        "bla_2006": {
            "total_items": len(bla_sections),
            "sections": sum(1 for s in bla_sections if s.chunk_type == "section"),
            "schedules": sum(1 for s in bla_sections if s.chunk_type == "schedule"),
        },
        "blr_2015": {
            "total_items": len(blr_sections),
            "rules": sum(1 for s in blr_sections if s.chunk_type == "rule"),
            "schedules": sum(1 for s in blr_sections if s.chunk_type == "schedule"),
            "form_stubs": sum(1 for s in blr_sections if s.chunk_type == "form_stub"),
        },
        "act_2026": {
            "total_sections": len(act_2026_sections),
            "translated_en": sum(1 for s in act_2026_sections if s.text_en),
            "note": (
                "OK"
                if act_2026_sections
                else "Pending clean Unicode/OCR pages at data/processed/act_2026_raw_pages.jsonl "
                "(source PDF uses legacy/custom Bangla font encoding)."
            ),
        },
        "amendment_map_stats": amendment_map["stats"],
        "chunks": {
            "total_chunks": len(chunks),
            "max_token_count": max((c.token_count for c in chunks), default=0),
            "avg_token_count": round(
                sum(c.token_count for c in chunks) / max(1, len(chunks)), 1
            ),
        },
    }
    with (processed_dir / "ingestion_qc_report.json").open("w", encoding="utf-8") as f:
        json.dump(qc_report, f, ensure_ascii=False, indent=2)

    logger.info("Ingestion QC summary: %s", json.dumps(qc_report, indent=2))
    return qc_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BD-L-MAIN-RAG offline corpus ingestion.")
    parser.add_argument(
        "--skip-translation",
        action="store_true",
        help="Skip DeepSeek API translation for Act 2026 sections.",
    )
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_ingestion(settings=settings, skip_translation=args.skip_translation)


if __name__ == "__main__":
    main()
