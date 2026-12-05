"""Embedding model + ChromaDB retrieval for LKY RAG."""

from __future__ import annotations

import logging
import os
from threading import Lock
from typing import Any, Dict, List

# Disable ChromaDB telemetry before importing chromadb.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
os.environ.setdefault("POSTHOG_DISABLED", "True")

# Silence noisy Chroma/PostHog telemetry errors in terminal output.
for _logger_name in ("chromadb.telemetry", "chromadb.telemetry.product.posthog"):
    logging.getLogger(_logger_name).setLevel(logging.CRITICAL)

from src.config import CHROMA_PATH, COLLECTION_NAME, DATA_PATH, EMBEDDING_MODEL_NAME, TOP_K

_embedding_model = None
_collection = None
_embedding_model_lock = Lock()
_collection_lock = Lock()
_ingest_lock = Lock()
_ingest_attempted = False


def get_embedding_model():
    """Lazily load and cache the embedding model (first use only)."""
    global _embedding_model
    if _embedding_model is None:
        with _embedding_model_lock:
            if _embedding_model is None:
                from sentence_transformers import SentenceTransformer

                _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def _collection_ready() -> bool:
    """Return True when the Chroma dir exists and contains the target collection."""
    if not os.path.isdir(CHROMA_PATH):
        return False
    try:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        names = [c.name for c in client.list_collections()]
        return COLLECTION_NAME in names
    except Exception:
        return False


def ensure_index_ready() -> None:
    """Build the vector index on first launch if it's missing (e.g. fresh cloud deploy)."""
    global _ingest_attempted
    if _collection_ready():
        return
    with _ingest_lock:
        if _ingest_attempted or _collection_ready():
            _ingest_attempted = True
            return
        _ingest_attempted = True
        from src.ingestion.indexer import ingest_documents

        ingest_documents(data_dir=DATA_PATH, chroma_path=CHROMA_PATH)


def get_collection():
    """Lazily connect to the local ChromaDB collection (first use only)."""
    global _collection
    if _collection is None:
        with _collection_lock:
            if _collection is None:
                import chromadb
                from chromadb.config import Settings

                # Re-apply in case chromadb configured loggers on import.
                for _logger_name in ("chromadb.telemetry", "chromadb.telemetry.product.posthog"):
                    logging.getLogger(_logger_name).setLevel(logging.CRITICAL)

                ensure_index_ready()

                client = chromadb.PersistentClient(
                    path=CHROMA_PATH,
                    settings=Settings(anonymized_telemetry=False),
                )
                _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def _normalize_source(meta: Dict[str, Any], score: float, excerpt: str) -> Dict[str, Any]:
    """Normalize a retrieved chunk into the public source schema."""
    title = str(meta.get("title", "Unknown Title")).strip()
    date = str(meta.get("date", "Unknown")).strip()
    return {
        "title": title,
        "date": date,
        "source_file": str(meta.get("source_file", "")),
        "score": round(float(score), 4),
        "excerpt": excerpt.strip(),
        "citation": f"[{title}, {date}]",
    }


def retrieve_sources(question: str, top_k: int = TOP_K) -> Dict[str, Any]:
    """Retrieve top matching chunks and compute the max similarity score."""
    embedding_model = get_embedding_model()
    collection = get_collection()
    query_embedding = embedding_model.encode(f"query: {question}").tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    sources: List[Dict[str, Any]] = []
    for doc, meta, distance in zip(documents, metadatas, distances):
        # Chroma cosine distance: 0 = identical, 2 = opposite. Convert to similarity.
        similarity = 1 - float(distance)
        sources.append(_normalize_source(meta or {}, similarity, doc or ""))

    max_score = sources[0]["score"] if sources else 0.0
    return {"sources": sources, "max_score": max_score}
