"""Hard refusal guardrail for weak retrieval matches."""

from __future__ import annotations

from typing import Any, Dict, List

from src.config import SIMILARITY_THRESHOLD


def should_refuse(sources: List[Dict[str, Any]], max_score: float, threshold: float = SIMILARITY_THRESHOLD) -> bool:
    """Return True when retrieval is missing or below the similarity threshold."""
    if not sources:
        return True
    return float(max_score) < float(threshold)
