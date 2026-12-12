from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import chromadb
import torch
from sentence_transformers import SentenceTransformer

from src.config import Settings
from src.schemas import LegalChunk

logger = logging.getLogger(__name__)


def _resolve_device(preferred: str) -> str:
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    if preferred == "cuda":
        logger.warning("CUDA requested but torch.cuda.is_available() is False; using CPU.")
    return "cpu"


def _chunk_to_embed_text(chunk: LegalChunk) -> str:
    header = f"{chunk.act_name} | Section {chunk.section_number}: {chunk.section_title}"
    body = chunk.text_en or chunk.text_bn or ""
    return f"{header}\n{body}".strip()


class DenseRetriever:
    """ChromaDB + BAAI/bge-m3 multilingual dense retriever."""

    def __init__(
        self,
        settings: Settings,
        chunks_by_id: dict[str, LegalChunk] | None = None,
    ) -> None:
        self.settings = settings
        self.device = _resolve_device(settings.embedding_device)
        self.model = SentenceTransformer(
            settings.embeddings.model_name,
            device=self.device,
            model_kwargs={"use_safetensors": False} if "bge-m3" in settings.embeddings.model_name else {},
        )
        self.client = self._make_client()
        self.collection = self.client.get_or_create_collection(
            name=settings.corpus.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self.chunks_by_id = chunks_by_id or {}

    def _make_client(self) -> chromadb.ClientAPI:
        if self.settings.chroma_mode == "http":
            return chromadb.HttpClient(
                host=self.settings.chroma_host,
                port=self.settings.chroma_port,
            )
        chroma_dir = self.settings.resolve_path(self.settings.paths.chroma_dir)
        chroma_dir.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(chroma_dir))

    def index_chunks(self, chunks: list[LegalChunk], reset: bool = True) -> int:
        if reset:
            try:
                self.client.delete_collection(self.settings.corpus.chroma_collection)
            except Exception:
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.settings.corpus.chroma_collection,
                metadata={"hnsw:space": "cosine"},
            )

        texts = [_chunk_to_embed_text(c) for c in chunks]
        logger.info(
            "Encoding %d chunks with %s on %s...",
            len(texts),
            self.settings.embeddings.model_name,
            self.device,
        )
        embeddings = self.model.encode(
            texts,
            batch_size=self.settings.embeddings.batch_size,
            normalize_embeddings=self.settings.embeddings.normalize_embeddings,
            show_progress_bar=True,
        )

        # Upsert in batches of 200
        batch_size = 200
        for start in range(0, len(chunks), batch_size):
            end = min(start + batch_size, len(chunks))
            batch = chunks[start:end]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=texts[start:end],
                embeddings=embeddings[start:end].tolist(),
                metadatas=[
                    {
                        "parent_section_id": c.parent_section_id,
                        "doc_id": c.doc_id,
                        "act_name": c.act_name,
                        "effective_year": c.effective_year,
                        "chunk_type": c.chunk_type,
                        "section_number": c.section_number,
                        "conflicts_with_2026": c.conflicts_with_2026,
                    }
                    for c in batch
                ],
            )
            for c in batch:
                self.chunks_by_id[c.chunk_id] = c

        logger.info("Indexed %d chunks into ChromaDB collection '%s'", len(chunks), self.collection.name)
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 15,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[LegalChunk, float]]:
        q_emb = self.model.encode(
            [query],
            normalize_embeddings=self.settings.embeddings.normalize_embeddings,
            show_progress_bar=False,
        )[0].tolist()

        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            where=where,
        )
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]

        results: list[tuple[LegalChunk, float]] = []
        for cid, dist in zip(ids, distances):
            chunk = self.chunks_by_id.get(cid)
            if chunk is not None:
                similarity = 1.0 - float(dist)
                results.append((chunk, similarity))
        return results


def load_chunks_jsonl(path: Path) -> list[LegalChunk]:
    chunks: list[LegalChunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(LegalChunk(**json.loads(line)))
    return chunks
