"""Gemini generation + RAG orchestration for the LKY chatbot."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.config import CONTEXT_K, GEMINI_API_KEY, GEMINI_MODEL, REFUSAL_MESSAGE, SIMILARITY_THRESHOLD, TOP_K
from src.prompts.lky_persona import SYSTEM_PROMPT
from src.rag.guardrail import should_refuse
from src.rag.retriever import retrieve_sources

load_dotenv()

_gemini_client: genai.Client | None = None


def get_gemini_client() -> genai.Client:
    """Lazily create the Gemini client."""
    global _gemini_client
    if _gemini_client is None:
        api_key = os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your environment or a .env file."
            )
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _format_context(sources: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a prompt context block."""
    blocks: List[str] = []
    for i, source in enumerate(sources, start=1):
        blocks.append(
            "\n".join(
                [
                    f"--- Source {i} ---",
                    f"Exact Title: {source['title']}",
                    f"Date: {source['date']}",
                    f"Excerpt: {source['excerpt']}",
                ]
            )
        )
    return "\n\n".join(blocks)


def _ensure_citations(answer: str, sources: List[Dict[str, Any]]) -> str:
    """Append exact citations if the model omitted them (defensive safeguard)."""
    citations: List[str] = []
    seen: set[str] = set()
    for source in sources:
        citation = source["citation"]
        if citation not in seen:
            citations.append(citation)
            seen.add(citation)

    if not citations:
        return answer
    if any(citation in answer for citation in citations):
        return answer
    return answer.rstrip() + "\n\nSources: " + " ".join(citations)


def generate_grounded_answer(question: str, sources: List[Dict[str, Any]]) -> str:
    """Generate an answer using only retrieved context."""
    context = _format_context(sources)
    client = get_gemini_client()
    prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above. End with exact source citations in the required format."
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )
    answer = (response.text or "").strip()
    return _ensure_citations(answer, sources)


def ask_lky(question: str) -> Dict[str, Any]:
    """
    Answer a question as LKY using RAG with a hard refusal guardrail.

    Returns:
        {
            "answer": str,
            "sources": list,      # retrieved sources with scores/metadata
            "max_score": float,   # top similarity score
            "refused": bool       # True when guardrail triggered
        }
    """
    question = (question or "").strip()
    if not question:
        return {
            "answer": "Ask a question about Singapore, governance, or the historical record I addressed.",
            "sources": [],
            "max_score": 0.0,
            "refused": True,
        }

    retrieval = retrieve_sources(question, top_k=TOP_K)
    sources = retrieval["sources"]
    max_score = float(retrieval["max_score"])

    # Hard refusal guardrail: do NOT call the LLM when retrieval is weak.
    if should_refuse(sources, max_score, threshold=SIMILARITY_THRESHOLD):
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": sources,
            "max_score": max_score,
            "refused": True,
        }

    context_sources = sources[:CONTEXT_K]
    try:
        answer = generate_grounded_answer(question, context_sources)
    except Exception as e:
        return {
            "answer": f"Error contacting Gemini API: {e}",
            "sources": context_sources,
            "max_score": max_score,
            "refused": False,
        }

    return {
        "answer": answer,
        "sources": context_sources,
        "max_score": max_score,
        "refused": False,
    }


def format_cli_answer(result: Dict[str, Any]) -> str:
    """Format ask_lky() output for the CLI."""
    return str(result.get("answer", ""))
