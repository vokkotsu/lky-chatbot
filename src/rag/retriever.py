"""Embedding model + ChromaDB retrieval for LKY RAG."""

from __future__ import annotations

import os
from typing import Any, Dict, List

# Disable ChromaDB telemetry before importing chromadb.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_PATH, COLLECTION_NAME, EMBEDDING_MODEL_NAME, TOP_K

_embedding_model: SentenceTransformer | None = None
_collection = None


def get_embedding_model() -> SentenceTransformer:
    """Lazily load and cache the embedding model."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def get_collection():
    """Lazily connect to the local ChromaDB collection."""
    global _collection
    if _collection is None:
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
