"""Document parsing, metadata extraction, and cleaning for LKY transcripts."""

from __future__ import annotations

import os
import re
from typing import Dict, List

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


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
    """Extract a date from a filename (YYYY-MM-DD, YYYYMMDD, or year fallback)."""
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
    """Derive a human-readable title from a transcript filename."""
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"^(\d{4}-\d{2}-\d{2}|\d{8})[_\-\s]*", "", stem)
    stem = stem.replace("_", " ").replace("-", " ").strip()
    stem = re.sub(r"\s+", " ", stem)
    return stem if stem else os.path.splitext(filename)[0]


def _extract_header_field(lines: List[str], field_name: str) -> str:
    """Extract a `Field: value` header from the top lines of a transcript."""
    pattern = re.compile(rf"^{field_name}\s*:\s*(.+)$", re.IGNORECASE)
    for line in lines[:20]:
        match = pattern.match(line.strip())
        if match:
            return match.group(1).strip()
    return ""


def parse_metadata(filename: str, raw_text: str) -> Dict[str, str]:
    """Extract source metadata (title, date, speaker, source file) from a transcript."""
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

    speaker = _extract_header_field(lines, "speaker") or "Lee Kuan Yew"
    source = _extract_header_field(lines, "source") or filename

    return {
        "source_file": filename,
        "date": date,
        "title": title,
        "speaker": speaker,
        "source": source,
    }


def extract_text_from_file(file_path: str) -> str:
    """Read and clean text from supported transcript formats (.pdf, .txt, .md)."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file_path)
        pages = [(page.extract_text() or "") for page in reader.pages]
        return clean_transcript("\n".join(pages))

    if ext in (".txt", ".md"):
        # BOM-safe read for Windows-authored transcripts.
        with open(file_path, "r", encoding="utf-8-sig") as f:
            return clean_transcript(f.read())

    raise ValueError(f"Unsupported file type: {ext}")
