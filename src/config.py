"""Central configuration for the LKY RAG chatbot."""

from __future__ import annotations

import logging
import os
from pathlib import Path

# Disable Chroma/PostHog telemetry as early as possible (before chromadb import).
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
os.environ.setdefault("POSTHOG_DISABLED", "True")

# Silence Chroma telemetry loggers (including PostHog capture errors).
for _logger_name in ("chromadb.telemetry", "chromadb.telemetry.product.posthog"):
    logging.getLogger(_logger_name).setLevel(logging.CRITICAL)

from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Backwards-compatible string paths used by existing scripts.
DATA_PATH = str(DATA_DIR)
CHROMA_PATH = str(CHROMA_DIR)

# Retrieval / indexing
COLLECTION_NAME = "lky_speeches"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 8
CONTEXT_K = 3
SIMILARITY_THRESHOLD = 0.30

# LLM
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.1-flash-lite"

# Guardrail refusal
REFUSAL_MESSAGE = (
    "I have not addressed this specific matter in my public speeches or writings, "
    "and I do not speculate without facts."
)
