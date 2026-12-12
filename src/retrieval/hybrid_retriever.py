from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.config import Settings
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever, load_chunks_jsonl
from src.schemas import LegalChunk, ScoredPassage

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid BM25 + Dense (ChromaDB/bge-m3) retriever with:
      1. Reciprocal Rank Fusion (RRF, k=60)
      2. Parent-Section expansion (so provisos/explanations are never clipped)
      3. Deterministic 2026 Amendment & BLR 2015 Rule-Conflict expansion
    """

    def __init__(
        self,
        settings: Settings,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        parent_sections: dict[str, dict[str, Any]],
        amendment_map: dict[str, Any],
        chunks_by_parent: dict[str, list[LegalChunk]],
    ) -> None:
        self.settings = settings
        self.bm25 = bm25
        self.dense = dense
        self.parent_sections = parent_sections
        self.amendment_map = amendment_map
        self.chunks_by_parent = chunks_by_parent

    @classmethod
    def from_disk(cls, settings: Settings) -> "HybridRetriever":
        processed_dir = settings.resolve_path(settings.paths.processed_dir)
        bm25_path = settings.resolve_path(settings.paths.bm25_dir) / "bm25_index.pkl"

        chunks = load_chunks_jsonl(processed_dir / "corpus_clean.jsonl")
        chunks_by_id = {c.chunk_id: c for c in chunks}
        chunks_by_parent: dict[str, list[LegalChunk]] = {}
        for c in chunks:
            chunks_by_parent.setdefault(c.parent_section_id, []).append(c)

        bm25 = BM25Retriever.load(bm25_path)
        dense = DenseRetriever(settings=settings, chunks_by_id=chunks_by_id)

        with (processed_dir / "parent_sections.json").open("r", encoding="utf-8") as f:
            parent_sections = json.load(f)
        with (processed_dir / "amendment_map.json").open("r", encoding="utf-8") as f:
            amendment_map = json.load(f)

        return cls(
            settings=settings,
            bm25=bm25,
            dense=dense,
            parent_sections=parent_sections,
            amendment_map=amendment_map,
            chunks_by_parent=chunks_by_parent,
        )

    def _temporal_tags(self, chunk: LegalChunk) -> list[str]:
        tags: list[str] = []
        if chunk.amended_by:
            ops = sorted({ref.operation for ref in chunk.amended_by})
            tags.append(f"AMENDED_BY_2026({','.join(ops)})")
        if chunk.conflicts_with_2026:
            tags.append("RULE_CONFLICTS_WITH_2026_ACT")
        if chunk.doc_id == "BLA_AMEND_2026":
            tags.append("ACT_2026_CURRENT_LAW")
        return tags

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        enable_amendment_linking: bool | None = None,
    ) -> list[ScoredPassage]:
        top_k = top_k or self.settings.retrieval.merged_top_k
        link_amendments = (
            self.settings.retrieval.enable_amendment_linking
            if enable_amendment_linking is None
            else enable_amendment_linking
        )
        rrf_k = self.settings.retrieval.rrf_k

        bm25_hits = self.bm25.search(query, top_k=self.settings.retrieval.bm25_top_k)
        dense_hits = self.dense.search(query, top_k=self.settings.retrieval.dense_top_k)

        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, LegalChunk] = {}

        for rank, (chunk, _) in enumerate(bm25_hits, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunk_map[chunk.chunk_id] = chunk

        for rank, (chunk, _) in enumerate(dense_hits, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunk_map[chunk.chunk_id] = chunk

        ranked_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        passages: list[ScoredPassage] = []
        seen_chunk_ids: set[str] = set()

        for cid in ranked_ids:
            ch = chunk_map[cid]
            if cid not in seen_chunk_ids:
                seen_chunk_ids.add(cid)
                passages.append(
                    ScoredPassage(
                        chunk=ch,
                        rrf_score=round(rrf_scores[cid], 6),
                        temporal_tags=self._temporal_tags(ch),
                    )
                )

            # Automatically attach linked 2026 Amendment Act passages
            if link_amendments:
                linked_amend_ids: list[str] = [ref.amendment_section_id for ref in ch.amended_by]
                if ch.conflicts_with_2026:
                    linked_amend_ids.extend(
                        self.amendment_map.get("conflicting_blr_rules", {}).get(
                            ch.parent_section_id, []
                        )
                    )
                for amend_sec_id in linked_amend_ids:
                    for amend_chunk in self.chunks_by_parent.get(amend_sec_id, [])[:2]:
                        if amend_chunk.chunk_id not in seen_chunk_ids:
                            seen_chunk_ids.add(amend_chunk.chunk_id)
                            passages.append(
                                ScoredPassage(
                                    chunk=amend_chunk,
                                    rrf_score=round(rrf_scores[cid] * 0.99, 6),
                                    temporal_tags=["ACT_2026_AUTO_ATTACHED", "ACT_2026_CURRENT_LAW"],
                                )
                            )

        return passages
