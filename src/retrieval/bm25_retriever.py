from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.schemas import LegalChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u0980-\u09FF]+")


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize English + Bangla legal text preserving section numbers and statutory terms."""
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _chunk_to_lexical_text(chunk: LegalChunk) -> str:
    parts = [
        chunk.act_name,
        f"Section {chunk.section_number}",
        f"Rule {chunk.section_number}" if chunk.chunk_type == "rule" else "",
        f"ধারা {chunk.section_number}",
        chunk.chapter_title,
        chunk.section_title,
        chunk.text_en,
        chunk.text_bn or "",
    ]
    return " ".join(p for p in parts if p)


class BM25Retriever:
    """Bilingual lexical retriever over LegalChunks."""

    def __init__(self, chunks: list[LegalChunk], bm25: BM25Okapi) -> None:
        self.chunks = chunks
        self.bm25 = bm25

    @classmethod
    def build(cls, chunks: list[LegalChunk]) -> "BM25Retriever":
        tokenized = [tokenize_bilingual(_chunk_to_lexical_text(c)) for c in chunks]
        bm25 = BM25Okapi(tokenized)
        logger.info("Built BM25 index over %d legal chunks", len(chunks))
        return cls(chunks=chunks, bm25=bm25)

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [c.model_dump() for c in self.chunks],
            "bm25": self.bm25,
        }
        with out_path.open("wb") as f:
            pickle.dump(payload, f)
        logger.info("Saved BM25 index to %s", out_path)

    @classmethod
    def load(cls, path: Path) -> "BM25Retriever":
        with path.open("rb") as f:
            payload = pickle.load(f)
        chunks = [LegalChunk(**c) for c in payload["chunks"]]
        return cls(chunks=chunks, bm25=payload["bm25"])

    def search(self, query: str, top_k: int = 15) -> list[tuple[LegalChunk, float]]:
        tokens = tokenize_bilingual(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked_idx if scores[i] > 0.0]
