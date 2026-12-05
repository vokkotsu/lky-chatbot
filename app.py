"""Streamlit entrypoint for the LKY RAG chatbot."""

from __future__ import annotations

# Streamlit Community Cloud (Linux) ships an older system sqlite3; ChromaDB needs >=3.35.
# Swap in pysqlite3 when available. No-op on Windows/local runs where it isn't installed.
try:
    __import__("pysqlite3")
    import sys

    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except Exception:
    pass

# Prevent Streamlit's local-source watcher from traversing torch.classes.
try:
    import torch

    torch.classes.__path__ = []
except Exception:
    pass

import streamlit as st

from src.ui.components import (
    handle_pending_question,
    init_chat_state,
    render_chat_history,
    render_chat_input,
    render_sidebar,
)

st.set_page_config(
    page_title="LKY RAG Chatbot",
    page_icon="🇸🇬",
    layout="wide",
)


def main() -> None:
    """Render the Streamlit app."""
    init_chat_state()

    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; max-width: 1100px; }
        .lky-title { font-family: Georgia, "Times New Roman", serif; font-size: 2.2rem; font-weight: 700; margin-bottom: 0.1rem; }
        .lky-sub { color: #4b5563; margin-bottom: 1.25rem; font-size: 1rem; }
        .stChatMessage { border-radius: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_sidebar()

    st.markdown('<div class="lky-title">Lee Kuan Yew RAG Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="lky-sub">A grounded persona demo: answers are constrained to retrieved speech excerpts, with citations and a hard refusal guardrail.</div>',
        unsafe_allow_html=True,
    )

    render_chat_history()
    handle_pending_question()
    render_chat_input()


if __name__ == "__main__":
    main()
