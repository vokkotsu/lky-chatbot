"""Reusable Streamlit UI components for the LKY RAG chatbot."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import streamlit as st

from src.config import CHROMA_PATH, SIMILARITY_THRESHOLD
from src.rag.generator import ask_lky

SAMPLE_QUESTIONS = [
    "How did Lee Kuan Yew view the survival of Singapore after separation in 1965?",
    "Why did Lee Kuan Yew believe meritocracy and clean government were essential?",
    "How did Lee Kuan Yew think small states should navigate US-China relations?",
    "What do you think of cryptocurrency in 2026?",
]


def init_chat_state() -> None:
    """Initialize Streamlit session state for chat."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "I speak only from the retrieved record of Lee Kuan Yew's speeches and writings. "
                    "Ask a question grounded in that record."
                ),
                "meta": None,
            }
        ]
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""


def render_sources(meta: Dict[str, Any]) -> None:
    """Render the retrieval/guardrail debug panel for an assistant response."""
    sources: List[Dict[str, Any]] = meta.get("sources", [])
    max_score = float(meta.get("max_score", 0.0))
    refused = bool(meta.get("refused", False))

    with st.expander("🔍 RAG Retrieval & Guardrail", expanded=False):
        status = "REFUSED (hard guardrail)" if refused else "PASSED (grounded answer)"
        st.markdown(f"**Guardrail status:** {status}")
        st.markdown(
            f"**Top similarity score:** `{max_score:.4f}`  \n"
            f"**Threshold:** `{SIMILARITY_THRESHOLD:.2f}` (refuse when top score is below threshold)"
        )
        if not sources:
            st.caption("No retrieved chunks.")
            return

        for i, src in enumerate(sources, start=1):
            title = src.get("title", "Unknown")
            date = src.get("date", "Unknown")
            score = float(src.get("score", 0.0))
            excerpt = str(src.get("excerpt", "")).strip()
            st.markdown(f"**{i}. {title}**  \n{date}  \nSimilarity: `{score:.4f}`")
            if excerpt:
                st.code(excerpt[:700] + ("..." if len(excerpt) > 700 else ""), language="text")


def _append_message(role: str, content: str, meta: Dict[str, Any] | None = None) -> None:
    st.session_state.messages.append({"role": role, "content": content, "meta": meta})


def handle_question(question: str) -> None:
    """Process a user question through retrieval + guardrail + generation."""
    question = (question or "").strip()
    if not question:
        return

    _append_message("user", question, None)

    # Friendly preflight: auto-build the index on a fresh deploy (e.g. Streamlit Cloud).
    if not os.path.exists(CHROMA_PATH):
        with st.spinner("Building the vector index from data/ (first launch only)..."):
            try:
                from src.rag.retriever import ensure_index_ready

                ensure_index_ready()
            except Exception as e:
                _append_message(
                    "assistant",
                    f"Could not build the local index automatically: {e}",
                    {"sources": [], "max_score": 0.0, "refused": True},
                )
                return

    if not os.getenv("GEMINI_API_KEY"):
        # We can still run retrieval/guardrail; ask_lky will refuse only on weak retrieval,
        # but generation requires the key. Try retrieval first for transparency.
        try:
            result = ask_lky(question)
        except Exception:
            result = {
                "answer": "GEMINI_API_KEY is not set. Add it to a `.env` file to generate grounded answers.",
                "sources": [],
                "max_score": 0.0,
                "refused": True,
            }
        _append_message("assistant", result["answer"], result)
        return

    with st.spinner("Retrieving from the historical record..."):
        result = ask_lky(question)

    _append_message("assistant", result["answer"], result)


def render_sidebar() -> None:
    """Render the sidebar with sample questions and controls."""
    with st.sidebar:
        st.markdown("### 🇸🇬 LKY RAG Chatbot")
        st.caption("Grounded answers from historical speeches, with a hard refusal guardrail.")
        st.markdown("#### Sample questions")
        st.caption("Includes one out-of-scope question to demonstrate the guardrail.")
        for q in SAMPLE_QUESTIONS:
            if st.button(q, use_container_width=True):
                st.session_state.pending_question = q

        st.divider()
        st.markdown("#### How it works")
        st.markdown(
            f"- Retrieves top speech chunks from local ChromaDB (`BAAI/bge-small-en-v1.5`)\n"
            f"- Hard refusal when top similarity `< {SIMILARITY_THRESHOLD:.2f}` (no LLM call)\n"
            "- Grounded answers cite exact `[Speech Title, YYYY-MM-DD]`\n"
            "- Corpus lives in `data/`; rebuild index with `python ingest.py`"
        )
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = st.session_state.messages[:1]
            st.rerun()


def render_chat_history() -> None:
    """Render the existing chat messages."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                render_sources(msg["meta"])


def handle_pending_question() -> None:
    """Process a queued sample question (set by sidebar button)."""
    pending = st.session_state.pending_question
    if pending:
        st.session_state.pending_question = ""
        handle_question(pending)
        st.rerun()


def render_chat_input() -> None:
    """Render the chat input and process submissions."""
    prompt = st.chat_input("Ask about governance, Singapore, geopolitics, or the historical record...")
    if prompt:
        handle_question(prompt)
        st.rerun()
