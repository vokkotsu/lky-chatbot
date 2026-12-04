import os
from typing import Dict, List

import streamlit as st

from retrieve_and_generate import REFUSAL_MESSAGE, SIMILARITY_THRESHOLD, ask_lky

st.set_page_config(
    page_title="LKY RAG Chatbot",
    page_icon="🇸🇬",
    layout="wide",
)

SAMPLE_QUESTIONS = [
    "How did Lee Kuan Yew view the survival of Singapore after separation in 1965?",
    "Why did Lee Kuan Yew believe meritocracy and clean government were essential?",
    "How did Lee Kuan Yew think small states should navigate US-China relations?",
    "What do you think of cryptocurrency in 2026?",
]


def _init_state() -> None:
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


def _render_sources(meta: Dict) -> None:
    sources: List[Dict] = meta.get("sources", [])
    max_score = meta.get("max_score", 0.0)
    refused = meta.get("refused", False)

    label = "🔍 RAG Retrieval & Guardrail"
    with st.expander(label, expanded=False):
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
            score = src.get("score", 0.0)
            excerpt = src.get("excerpt", "").strip()
            st.markdown(f"**{i}. {title}**  \n{date}  \nSimilarity: `{score:.4f}`")
            if excerpt:
                st.code(excerpt[:700] + ("..." if len(excerpt) > 700 else ""), language="text")


def _handle_question(question: str) -> None:
    question = (question or "").strip()
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question, "meta": None})

    # Friendly preflight checks for common setup issues.
    if not os.path.exists("./chroma_db"):
        answer = (
            "The local ChromaDB index was not found. Run `python ingest.py` first to build "
            "the vector database from the `data/` transcripts."
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "meta": {"sources": [], "max_score": 0.0, "refused": True}}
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
        st.session_state.messages.append({"role": "assistant", "content": result["answer"], "meta": result})
        return

    with st.spinner("Retrieving from the historical record..."):
        result = ask_lky(question)

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "meta": result}
    )


def main() -> None:
    _init_state()

    # Editorial/minimal styling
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

    st.markdown('<div class="lky-title">Lee Kuan Yew RAG Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="lky-sub">A grounded persona demo: answers are constrained to retrieved speech excerpts, with citations and a hard refusal guardrail.</div>',
        unsafe_allow_html=True,
    )

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_sources(msg["meta"])

    # Handle pending sample question click
    pending = st.session_state.pending_question
    if pending:
        st.session_state.pending_question = ""
        _handle_question(pending)
        st.rerun()

    # Chat input
    prompt = st.chat_input("Ask about governance, Singapore, geopolitics, or the historical record...")
    if prompt:
        _handle_question(prompt)
        st.rerun()


if __name__ == "__main__":
    main()
