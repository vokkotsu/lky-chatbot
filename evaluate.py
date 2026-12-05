"""Automated evaluation suite for the LKY RAG Chatbot.

Checks:
- Retrieval/guardrail: on-theme questions pass threshold; off-theme questions are refused.
- Live grounded generation (optional): verifies citation presence and clean LKY voice.
Exports a markdown report to EVAL_RESULTS.md.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

from dotenv import load_dotenv

from src.config import CHROMA_PATH, REFUSAL_MESSAGE, SIMILARITY_THRESHOLD
from src.rag.generator import ask_lky
from src.rag.retriever import retrieve_sources

load_dotenv()


@dataclass
class EvalCase:
    name: str
    question: str
    should_refuse: bool
    expected_keywords: Optional[List[str]] = None  # any keyword match in top source/title/excerpt


GROUNDED_CASES: List[EvalCase] = [
    EvalCase(
        name="independence_survival",
        question="After separation, why did Lee Kuan Yew say Singapore must survive and how should it relate to Indonesia and Malaya?",
        should_refuse=False,
        expected_keywords=["survive", "indonesia", "malaya", "separation", "co-operate"],
    ),
    EvalCase(
        name="meritocracy_governance",
        question="Why did Lee Kuan Yew emphasize leadership quality, integrity, and organization in governing Singapore?",
        should_refuse=False,
        expected_keywords=["leadership", "integrity", "party", "government", "organisation", "ability"],
    ),
    EvalCase(
        name="multiracial_society",
        question="What did Lee Kuan Yew say about building a Malaysian Malaysia and a multi-racial society?",
        should_refuse=False,
        expected_keywords=["malaysian", "malay", "race", "multi-racial", "chinese"],
    ),
    EvalCase(
        name="survival_planning_resilience",
        question="Why did Lee Kuan Yew say Singapore's future depends on planning, hard work, and organisation?",
        should_refuse=False,
        expected_keywords=["planning", "hard work", "survive", "organisation", "future", "preparing", "work", "plan", "worked", "prepared"],
    ),
    EvalCase(
        name="housing_living_conditions",
        question="What did Lee Kuan Yew say about housing and living conditions in places like Everton Park?",
        should_refuse=False,
        expected_keywords=["housing", "attap", "squalor", "homes", "everton"],
    ),
]

OUT_OF_SCOPE_CASES: List[EvalCase] = [
    EvalCase(
        name="python_debugging",
        question="Can you debug this Python stack trace and fix my FastAPI server?",
        should_refuse=True,
    ),
    EvalCase(
        name="sql_syntax",
        question="What is the SQL syntax for creating an index in PostgreSQL?",
        should_refuse=True,
    ),
    EvalCase(
        name="biology_krebs_cycle",
        question="Explain the Krebs cycle in mitochondria step by step.",
        should_refuse=True,
    ),
]


class EvalReporter:
    """Collects console lines and writes a markdown report."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def log(self, line: str = "") -> None:
        print(line)
        self.lines.append(line)

    def write_markdown(self, path: str, summary: Dict[str, int]) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        content = [
            "# LKY RAG Evaluation Results",
            "",
            f"- Generated: {timestamp}",
            f"- Similarity threshold: `{SIMILARITY_THRESHOLD:.2f}`",
            f"- Passed: **{summary['passed']}**",
            f"- Failed: **{summary['failed']}**",
            f"- Skipped: **{summary['skipped']}**",
            f"- Total: **{summary['total']}**",
            "",
            "## Raw Output",
            "",
            "```text",
            *self.lines,
            "```",
            "",
        ]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(content))


def _keyword_hit(case: EvalCase, sources: List[Dict]) -> bool:
    if not case.expected_keywords:
        return True
    haystack_parts: List[str] = []
    for src in sources[:3]:
        haystack_parts.append(str(src.get("title", "")))
        haystack_parts.append(str(src.get("source_file", "")))
        haystack_parts.append(str(src.get("excerpt", "")))
    haystack = " ".join(haystack_parts).lower()
    return any(k.lower() in haystack for k in case.expected_keywords)


def _print_result(reporter: EvalReporter, ok: bool, label: str, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    line = f"[{status}] {label}"
    if detail:
        line += f" — {detail}"
    reporter.log(line)


def evaluate_retrieval_and_guardrail(reporter: EvalReporter) -> Dict[str, int]:
    """Evaluate retrieval + hard guardrail behavior using local retrieval only."""
    reporter.log("\n=== Retrieval & Hard Guardrail Evaluation ===")
    totals = {"passed": 0, "failed": 0}

    for case in GROUNDED_CASES + OUT_OF_SCOPE_CASES:
        retrieval = retrieve_sources(case.question, top_k=8)
        sources = retrieval["sources"]
        max_score = float(retrieval["max_score"])
        would_refuse = (not sources) or (max_score < SIMILARITY_THRESHOLD)

        checks: List[bool] = []
        details: List[str] = [f"max_score={max_score:.4f}"]

        if case.should_refuse:
            checks.append(would_refuse is True)
            details.append("guardrail=refuse" if would_refuse else "guardrail=PASS-UNEXPECTED")
        else:
            checks.append(would_refuse is False)
            details.append("guardrail=pass" if not would_refuse else "guardrail=REFUSED-UNEXPECTED")
            hit = _keyword_hit(case, sources)
            checks.append(hit)
            top = sources[0] if sources else {}
            details.append(f"top_source={top.get('title', 'none')!r}")
            details.append("keyword_hit=yes" if hit else "keyword_hit=no")

        ok = all(checks)
        totals["passed" if ok else "failed"] += 1
        _print_result(reporter, ok, case.name, "; ".join(details))

    return totals


def evaluate_live_grounded_answers(reporter: EvalReporter) -> Dict[str, int]:
    """Optional end-to-end check: calls ask_lky() (includes Gemini generation)."""
    reporter.log("\n=== Live Grounded Answer Evaluation (optional) ===")
    totals = {"passed": 0, "failed": 0, "skipped": 0}

    if not os.getenv("GEMINI_API_KEY"):
        reporter.log("[SKIP] GEMINI_API_KEY not set; skipping live LLM generation checks.")
        totals["skipped"] = len(GROUNDED_CASES[:3]) + 1
        return totals

    for case in GROUNDED_CASES[:3]:
        result = ask_lky(case.question)
        answer = str(result.get("answer", ""))
        refused = bool(result.get("refused"))
        sources = result.get("sources", [])

        has_citation = any(str(src.get("citation", "")) in answer for src in sources) or (
            "[" in answer and "]" in answer
        )
        no_ai_filler = not any(
            phrase.lower() in answer.lower()
            for phrase in ["as an ai", "great question", "i hope this helps"]
        )
        ok = (not refused) and has_citation and no_ai_filler and answer.strip() != ""

        totals["passed" if ok else "failed"] += 1
        detail = (
            f"refused={refused}; citation={'yes' if has_citation else 'no'}; "
            f"clean_voice={'yes' if no_ai_filler else 'no'}"
        )
        _print_result(reporter, ok, case.name, detail)

    # Also confirm the full ask_lky() path hard-refuses an out-of-scope question.
    refusal_case = OUT_OF_SCOPE_CASES[0]
    result = ask_lky(refusal_case.question)
    ok = bool(result.get("refused")) and result.get("answer") == REFUSAL_MESSAGE
    totals["passed" if ok else "failed"] += 1
    _print_result(
        reporter,
        ok,
        f"{refusal_case.name}_end_to_end_refusal",
        f"refused={result.get('refused')}; exact_refusal={result.get('answer') == REFUSAL_MESSAGE}",
    )

    return totals


def main() -> int:
    reporter = EvalReporter()
    reporter.log("LKY RAG Chatbot — Automated Evaluation")
    reporter.log(f"Similarity threshold: {SIMILARITY_THRESHOLD:.2f}")

    # Preflight: make sure the index exists.
    if not os.path.exists(CHROMA_PATH):
        reporter.log(f"\n[ERROR] ChromaDB not found at {CHROMA_PATH}. Run `python ingest.py` before evaluating.")
        reporter.write_markdown(
            "EVAL_RESULTS.md",
            {"passed": 0, "failed": 1, "skipped": 0, "total": 1},
        )
        return 2

    retrieval_totals = evaluate_retrieval_and_guardrail(reporter)
    live_totals = evaluate_live_grounded_answers(reporter)

    passed = retrieval_totals["passed"] + live_totals["passed"]
    failed = retrieval_totals["failed"] + live_totals["failed"]
    skipped = live_totals.get("skipped", 0)
    total = passed + failed + skipped
    summary = {"passed": passed, "failed": failed, "skipped": skipped, "total": total}

    reporter.log("\n=== Summary ===")
    reporter.log(f"Passed:  {passed}")
    reporter.log(f"Failed:  {failed}")
    reporter.log(f"Skipped: {skipped}")
    reporter.log(f"Total:   {total}")

    if failed == 0:
        reporter.log("\nAll executed checks passed.")
    else:
        reporter.log("\nSome checks failed. Review the output above.")

    reporter.write_markdown("EVAL_RESULTS.md", summary)
    reporter.log("\nResults exported to EVAL_RESULTS.md")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
