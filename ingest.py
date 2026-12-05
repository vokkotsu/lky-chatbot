import os
import re
from typing import Dict, List, Tuple

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import tiktoken
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "data"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "lky_speeches"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


def load_embedding_model() -> SentenceTransformer:
    """Load the local embedding model used for both ingestion and retrieval."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


tokenizer = tiktoken.get_encoding("cl100k_base")


def length_function(text: str) -> int:
    return len(tokenizer.encode(text))


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=length_function,
    separators=["\n\n", "\n", ". ", "!", "?", " "],
)


def clean_transcript(text: str) -> str:
    """Remove common OCR/archive artifacts while preserving readable transcript text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"===== Page \d+ =====", "", text)
    # Catch folder paths with backslashes and standalone .doc filenames.
    text = re.sub(r"[a-zA-Z0-9_]+\\[a-zA-Z0-9_]+\\[a-zA-Z0-9_]+\.doc", "", text)
    text = re.sub(r"[a-zA-Z0-9_./\\-]+\.doc\b", "", text)
    text = re.sub(r"National Archives of Singapore", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[file content (begin|end)\]", "", text, flags=re.IGNORECASE)
    # Collapse excessive whitespace but keep paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_date_from_filename(filename: str) -> str:
    # Supports YYYY-MM-DD or YYYYMMDD in filenames.
    iso_match = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", filename)
    if iso_match:
        return f"{iso_match.group(1)}-{iso_match.group(2)}-{iso_match.group(3)}"
    compact_match = re.search(r"\b(\d{4})(\d{2})(\d{2})\b", filename)
    if compact_match:
        return f"{compact_match.group(1)}-{compact_match.group(2)}-{compact_match.group(3)}"
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", filename)
    if year_match:
        return f"{year_match.group(1)}-01-01"
    return "Unknown"


def _title_from_filename(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"^(\d{4}-\d{2}-\d{2}|\d{8})[_\-\s]*", "", stem)
    stem = stem.replace("_", " ").replace("-", " ").strip()
    stem = re.sub(r"\s+", " ", stem)
    return stem if stem else os.path.splitext(filename)[0]


def _extract_header_field(lines: List[str], field_name: str) -> str:
    pattern = re.compile(rf"^{field_name}\s*:\s*(.+)$", re.IGNORECASE)
    for line in lines[:20]:
        match = pattern.match(line.strip())
        if match:
            return match.group(1).strip()
    return ""


def parse_metadata(filename: str, raw_text: str) -> Dict[str, str]:
    """Extract source metadata from filename and leading header lines."""
    clean_text = clean_transcript(raw_text)
    lines = [line.strip() for line in clean_text.split("\n") if line.strip()]

    date = _extract_header_field(lines, "date") or _extract_date_from_filename(filename)
    # Normalize common date formats to YYYY-MM-DD when possible.
    date_match = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", date)
    if date_match:
        date = f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}"
    else:
        compact = re.search(r"\b(\d{4})(\d{2})(\d{2})\b", date)
        if compact:
            date = f"{compact.group(1)}-{compact.group(2)}-{compact.group(3)}"

    title = _extract_header_field(lines, "title")
    if not title:
        # Smart title extraction for archival transcripts.
        for line in lines[:40]:
            upper = line.upper()
            if (
                "TRANSCRIPT OF" in upper
                or "SPEECH BY" in upper
                or "PRESS CONFERENCE" in upper
                or "NATIONAL DAY RALLY" in upper
            ) and len(line) > 15:
                title = line
                break
    if not title:
        title = _title_from_filename(filename)

    title = re.sub(r"\s+", " ", title).strip()
    if len(title) > 200:
        title = title[:197] + "..."

    return {"source_file": filename, "date": date, "title": title}


def extract_text_from_file(file_path: str) -> str:
    """Read and clean text from supported transcript formats."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file_path)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return clean_transcript("\n".join(pages))

    if ext in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8-sig") as f:
            return clean_transcript(f.read())

    raise ValueError(f"Unsupported file type: {ext}")


def chunk_document(text: str) -> List[str]:
    if not text.strip():
        return []
    return [chunk.strip() for chunk in text_splitter.split_text(text) if chunk.strip()]


def get_collection(client: chromadb.PersistentClient):
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return client.create_collection(name=COLLECTION_NAME)


def ingest_documents(data_dir: str = DATA_DIR, chroma_path: str = CHROMA_PATH) -> Dict[str, int]:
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
    client = chromadb.PersistentClient(path=chroma_path)
    collection = get_collection(client)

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

    print(f"Ingestion complete. Indexed {stats['chunks']} chunks from {stats['files']} files into {chroma_path}.")
    return stats


if __name__ == "__main__":
    ingest_documents()
