from __future__ import annotations

import logging

from src.config import get_settings
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever, load_chunks_jsonl

logger = logging.getLogger(__name__)


def build_all_indexes() -> dict[str, int]:
    settings = get_settings()
    processed_dir = settings.resolve_path(settings.paths.processed_dir)
    bm25_dir = settings.resolve_path(settings.paths.bm25_dir)
    bm25_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks_jsonl(processed_dir / "corpus_clean.jsonl")
    logger.info("Loaded %d chunks from corpus_clean.jsonl", len(chunks))

    bm25 = BM25Retriever.build(chunks)
    bm25.save(bm25_dir / "bm25_index.pkl")

    dense = DenseRetriever(settings=settings)
    n_dense = dense.index_chunks(chunks, reset=True)

    return {"bm25_chunks": len(chunks), "dense_chunks": n_dense}


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    stats = build_all_indexes()
    logger.info("Indexing complete: %s", stats)


if __name__ == "__main__":
    main()
