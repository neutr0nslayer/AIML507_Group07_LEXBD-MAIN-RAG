from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pymupdf
from tqdm import tqdm

from src.config import get_settings

logger = logging.getLogger(__name__)


def _group_boxes_into_lines(results: list, y_tolerance: float = 18.0) -> str:
    """Sort EasyOCR (bbox, text, conf) results into clean reading-order lines."""
    items = []
    for bbox, text, conf in results:
        text = text.strip()
        if not text:
            continue
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        items.append((min(ys), min(xs), text))

    items.sort(key=lambda t: (t[0], t[1]))

    lines: list[list[tuple[float, str]]] = []
    line_ys: list[float] = []

    for y, x, text in items:
        placed = False
        for i, ly in enumerate(line_ys):
            if abs(y - ly) <= y_tolerance:
                lines[i].append((x, text))
                placed = True
                break
        if not placed:
            lines.append([(x, text)])
            line_ys.append(y)

    rendered = []
    for line in lines:
        line.sort(key=lambda t: t[0])
        rendered.append(" ".join(t[1] for t in line))
    return "\n".join(rendered)


def ocr_act_2026(
    pdf_path: Path,
    out_jsonl: Path,
    dpi: int = 250,
    use_gpu: bool = True,
    max_pages: int | None = None,
) -> int:
    """Render Act 2026 PDF pages to images and extract clean Unicode Bangla via EasyOCR."""
    import easyocr  # Lazy import so base ingestion works without easyocr

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: load already-processed page numbers
    done_pages: set[int] = set()
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_pages.add(int(json.loads(line)["page"]))

    reader = easyocr.Reader(["bn", "en"], gpu=use_gpu)
    doc = pymupdf.open(pdf_path)
    total = min(len(doc), max_pages) if max_pages else len(doc)

    logger.info(
        "Running EasyOCR (bn+en, gpu=%s) on %s (%d pages, %d already done)...",
        use_gpu,
        pdf_path.name,
        total,
        len(done_pages),
    )

    processed = 0
    with out_jsonl.open("a", encoding="utf-8") as out_f:
        for idx in tqdm(range(total), desc="OCR Act 2026"):
            page_num = idx + 1
            if page_num in done_pages:
                continue
            pix = doc[idx].get_pixmap(dpi=dpi)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                img = img[:, :, :3]
            results = reader.readtext(img)
            text_bn = _group_boxes_into_lines(results)
            out_f.write(
                json.dumps({"page": page_num, "text_bn": text_bn}, ensure_ascii=False) + "\n"
            )
            out_f.flush()
            processed += 1

    doc.close()
    logger.info("OCR complete: wrote %d new pages to %s", processed, out_jsonl)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR Bangladesh Labour (Amendment) Act, 2026 PDF.")
    parser.add_argument("--dpi", type=int, default=250)
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of CUDA GPU.")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page limit for testing.")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    pdf_path = settings.resolve_path(settings.paths.law_dir) / settings.corpus.amendment_2026_pdf
    out_jsonl = settings.resolve_path(settings.paths.processed_dir) / "act_2026_raw_pages.jsonl"
    ocr_act_2026(pdf_path=pdf_path, out_jsonl=out_jsonl, dpi=args.dpi, use_gpu=not args.cpu, max_pages=args.max_pages)


if __name__ == "__main__":
    main()
