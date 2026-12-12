from __future__ import annotations

import json
import logging
from pathlib import Path

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import Settings
from src.schemas import RawLegalSection

logger = logging.getLogger(__name__)

_TRANSLATION_SYSTEM_PROMPT = """You are an expert Bangladesh labor-law translator.
Translate the given Bangla statutory section from the Bangladesh Labour (Amendment) Act, 2026 (Act No. 43 of 2026) into precise, faithful legal English matching the exact terminology of the Bangladesh Labour Act, 2006.

Rules:
1. Preserve ALL section numbers, sub-section letters/numbers, and numeric values (days, Taka amounts, percentages, headcounts) exactly.
2. Preserve legislative patch phrasing clearly (e.g., "In section 118(1) of the Bangladesh Labour Act, 2006, for 'eleven' substitute 'thirteen'").
3. Do NOT add commentary or omit provisos ("Provided that...") or explanations.
4. Output ONLY the clean English statutory text."""


def load_cached_bilingual(cache_path: Path) -> dict[str, str]:
    """Load previously translated section_id -> text_en (and text_bn -> text_en) mappings."""
    if not cache_path.exists():
        return {}
    mapping: dict[str, str] = {}
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("text_en"):
                    if rec.get("section_id"):
                        mapping.setdefault(rec["section_id"], rec["text_en"])
                    if rec.get("text_bn"):
                        mapping[f"bn::{rec['text_bn'][:120]}"] = rec["text_en"]
    return mapping


def save_bilingual_cache(sections: list[RawLegalSection], cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        for sec in sections:
            f.write(
                json.dumps(
                    {
                        "section_id": sec.section_id,
                        "section_number": sec.section_number,
                        "margin_note_bn": sec.margin_note_bn,
                        "text_bn": sec.text_bn,
                        "text_en": sec.text_en,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=15))
def _translate_one(client: OpenAI, model: str, text_bn: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": _TRANSLATION_SYSTEM_PROMPT},
            {"role": "user", "content": text_bn},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def normalize_act_2026_bilingual(
    sections: list[RawLegalSection],
    settings: Settings,
    cache_path: Path,
    skip_api: bool = False,
) -> list[RawLegalSection]:
    """
    Populate `text_en` for Act 2026 Bangla sections using cached translations first,
    falling back to DeepSeek API for any missing sections.
    """
    if not sections:
        return sections

    cached = load_cached_bilingual(cache_path)
    for sec in sections:
        if not sec.text_en:
            bn_key = f"bn::{(sec.text_bn or '')[:120]}"
            if bn_key in cached:
                sec.text_en = cached[bn_key]
            elif sec.section_id in cached:
                sec.text_en = cached[sec.section_id]

    missing = [s for s in sections if not s.text_en]

    if missing and not skip_api:
        if not settings.deepseek_api_key:
            logger.warning(
                "DEEPSEEK_API_KEY not set; skipping translation for %d Act 2026 sections.",
                len(missing),
            )
        else:
            client = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                timeout=settings.llm.timeout_seconds,
            )
            logger.info("Translating %d Act 2026 sections via DeepSeek...", len(missing))
            for sec in missing:
                if sec.text_bn:
                    sec.text_en = _translate_one(client, settings.llm.model, sec.text_bn)
            save_bilingual_cache(sections, cache_path)
            logger.info("Saved bilingual cache to %s", cache_path)
    elif sections and not cache_path.exists():
        save_bilingual_cache(sections, cache_path)

    return sections
