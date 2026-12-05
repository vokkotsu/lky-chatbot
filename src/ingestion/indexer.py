"""Chunking, embedding, and ChromaDB indexing for LKY transcripts."""

from __future__ import annotations

import logging
import os
from typing import Dict, List

# Disable ChromaDB telemetry before importing chromadb.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
os.environ.setdefault("POSTHOG_DISABLED", "True")

import chromadb
import tiktoken
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

for _logger_name in ("chromadb.telemetry", "chromadb.telemetry.product.posthog"):
    logging.getLogger(_logger_name).setLevel(logging.CRITICAL)

from src.config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_PATH,
    EMBEDDING_MODEL_NAME,
    SUPPORTED_EXTENSIONS,
)
from src.ingestion.parser import extract_text_from_file, parse_metadata


_tokenizer = tiktoken.get_encoding("cl100k_base")


def _token_length(text: str) -> int:
    """Count tokens using the cl100k_base tokenizer."""
    return len(_tokenizer.encode(text))


def build_text_splitter() -> RecursiveCharacterTextSplitter:
    """Create the transcript chunker with configured size/overlap."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=_token_length,
        separators=["\n\n", "\n", ". ", "!", "?", " "],
    )


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the local embedding model used for ingestion and retrieval."""
    return SentenceTransformer(model_name)


def chunk_document(text: str) -> List[str]:
    """Split cleaned transcript text into non-empty chunks."""
    if not text.strip():
        return []
    splitter = build_text_splitter()
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def get_chroma_client(chroma_path: str = CHROMA_PATH) -> chromadb.PersistentClient:
    """Create a local persistent ChromaDB client with telemetry disabled."""
    return chromadb.PersistentClient(
        path=chroma_path,
        settings=Settings(anonymized_telemetry=False),
    )


def reset_collection(client: chromadb.PersistentClient, collection_name: str = COLLECTION_NAME):
    """Recreate the target collection from scratch."""
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    return client.create_collection(name=collection_name)


def ingest_documents(data_dir: str = DATA_PATH, chroma_path: str = CHROMA_PATH) -> Dict[str, int]:
    """Ingest supported transcript files into ChromaDB. Returns summary stats."""
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' not found.")

    files = sorted(
        f for f in os.listdir(data_dir) if f.lower().endswith(SUPPORTED_EXTENSIONS)
    )
    if not files:
        raise FileNotFoundError(
            f"No supported files found in '{data_dir}'. Add .txt, .md, or .pdf transcripts."
        )

    print(f"Loading embedding model ({EMBEDDING_MODEL_NAME})...")
    embedding_model = load_embedding_model()
    client = get_chroma_client(chroma_path)
    collection = reset_collection(client)

    stats = {"files": 0, "chunks": 0}
    print(f"Found {len(files)} files to process.")

    for filename in files:
        file_path = os.path.join(data_dir, filename)
        print(f"Processing {filename}...")
        try:
            text = extract_text_from_file(file_path)
            if not text:
                print(f"  Skipped {filename}: no extractable text.")
                continue

            metadata = parse_metadata(filename, text)
            chunks = chunk_document(text)
            if not chunks:
                print(f"  Skipped {filename}: no chunks produced.")
                continue

            ids: List[str] = []
            documents: List[str] = []
            metadatas: List[Dict[str, object]] = []
            embeddings: List[List[float]] = []

            for i, chunk in enumerate(chunks):
                ids.append(f"{metadata['source_file']}_{i}")
                documents.append(chunk)
                metadatas.append(
                    {
                        "source_file": metadata["source_file"],
                        "date": metadata["date"],
                        "title": metadata["title"],
                        "speaker": metadata.get("speaker", "Lee Kuan Yew"),
                        "source": metadata.get("source", metadata["source_file"]),
                        "chunk_index": i,
                    }
                )
                # BGE models perform best with explicit passage/query prefixes.
                embeddings.append(embedding_model.encode(f"passage: {chunk}").tolist())

            collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
            stats["files"] += 1
            stats["chunks"] += len(chunks)
            print(f"  Inserted {len(chunks)} chunks ({metadata['date']} | {metadata['title']})")
        except Exception as e:
            print(f"  Error processing {filename}: {e}")

    print(
        f"Ingestion complete. Indexed {stats['chunks']} chunks from {stats['files']} files into {chroma_path}."
    )
    return stats
