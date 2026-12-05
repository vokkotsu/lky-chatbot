"""Backwards-compatible CLI entrypoint and re-exports for the RAG pipeline."""

from src.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    CONTEXT_K,
    EMBEDDING_MODEL_NAME,
    GEMINI_MODEL,
    REFUSAL_MESSAGE,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from src.prompts.lky_persona import SYSTEM_PROMPT
from src.rag.generator import (
    ask_lky,
    format_cli_answer,
    generate_grounded_answer,
    get_gemini_client,
)
from src.rag.retriever import get_collection, get_embedding_model, retrieve_sources

__all__ = [
    "CHROMA_PATH",
    "COLLECTION_NAME",
    "CONTEXT_K",
    "EMBEDDING_MODEL_NAME",
    "GEMINI_MODEL",
    "REFUSAL_MESSAGE",
    "SIMILARITY_THRESHOLD",
    "TOP_K",
    "SYSTEM_PROMPT",
    "ask_lky",
    "format_cli_answer",
    "generate_grounded_answer",
    "get_gemini_client",
    "get_collection",
    "get_embedding_model",
    "retrieve_sources",
]


def _run_cli() -> None:
    """Simple CLI loop for manual RAG testing."""
    print("\nLKY RAG Chatbot is ready. Type your question below (or 'exit' to quit).")
    print(f"Guardrail: refuses when top similarity < {SIMILARITY_THRESHOLD:.2f}\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        result = ask_lky(user_input)
        print(f"\nDEBUG: Highest Similarity Score = {result['max_score']:.2f}")
        if result["sources"]:
            top = result["sources"][0]
            print(f"DEBUG: Top Source = {top['title']} ({top['date']})")
        print(f"\nLKY: {format_cli_answer(result)}\n")


if __name__ == "__main__":
    _run_cli()
