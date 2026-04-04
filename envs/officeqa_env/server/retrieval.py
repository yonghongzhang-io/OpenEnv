"""Retrieval logic for the OfficeQA environment.

Adapted from purple_agent/src/retrieval.py — finds the most relevant
Treasury Bulletin snippets for a given question.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Cache to avoid re-reading files on every question
_content_cache: dict[str, str] = {}
_preview_cache: dict[str, str] = {}

TREASURY_DATA_DIR = os.environ.get(
    "TREASURY_DATA_DIR",
    str(Path(__file__).parent.parent / "treasury_data"),
)

SNIPPET_CHARS = int(os.environ.get("SOURCE_MAX_CHARS", "8000"))
PREVIEW_CHARS = int(os.environ.get("SOURCE_PREVIEW_CHARS", "1000"))
MAX_FILES = int(os.environ.get("MAX_SOURCE_FILES", "2"))


def _list_source_files() -> list[str]:
    data_dir = Path(TREASURY_DATA_DIR)
    if not data_dir.exists():
        logger.warning(f"Treasury data dir not found: {data_dir}")
        return []
    return sorted(str(p) for p in data_dir.glob("*.txt"))


def _load_file(path: str) -> str:
    if path not in _content_cache:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                _content_cache[path] = f.read()
        except OSError as e:
            logger.warning(f"Cannot read {path}: {e}")
            _content_cache[path] = ""
    return _content_cache[path]


def _preview(path: str) -> str:
    if path not in _preview_cache:
        content = _load_file(path)
        mid = len(content) // 2
        _preview_cache[path] = (
            content[:PREVIEW_CHARS]
            + content[mid : mid + PREVIEW_CHARS // 2]
            + content[-PREVIEW_CHARS // 2 :]
        )
    return _preview_cache[path]


_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20[012]\d)\b")
_MONTH_MAP = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "from", "on", "by",
    "what", "which", "when", "where", "how", "much", "many", "was", "were", "is",
    "are", "did", "does", "do", "with", "at", "as", "that", "this", "these",
    "those", "using", "based", "according", "reported", "specifically", "only",
    "calendar", "monthly", "individual", "values", "between", "fiscal", "year",
    "treasury", "bulletin", "table", "amount", "value", "number", "nominal",
    "dollars", "millions", "billions", "trillions",
}


def _extract_years(text: str) -> list[str]:
    return list(set(_YEAR_RE.findall(text)))


def _keyword_score(query_tokens: set[str], text: str) -> int:
    lower = text.lower()
    return sum(1 for tok in query_tokens if tok in lower)


def _date_prefilter(question: str, all_files: list[str]) -> list[str]:
    """Keep only files whose name contains any year mentioned in the question."""
    years = _extract_years(question)
    if not years:
        return all_files

    # Treasury bulletins are named like treasury_bulletin_1941_01.txt
    # A question about 1940 data is likely in a bulletin from 1940 or 1941
    candidate_years = set(years)
    for y in list(years):
        candidate_years.add(str(int(y) + 1))  # bulletin published year after

    filtered = [f for f in all_files if any(y in Path(f).stem for y in candidate_years)]
    return filtered if filtered else all_files


def _rank_files(question: str, files: list[str]) -> list[str]:
    tokens = {
        w for w in re.findall(r"\b[a-z]{3,}\b", question.lower())
        if w not in _STOPWORDS
    }
    scored = []
    for path in files:
        preview = _preview(path)
        score = _keyword_score(tokens, preview)
        scored.append((score, path))
    scored.sort(key=lambda x: -x[0])
    return [p for _, p in scored]


def _extract_snippet(content: str, question: str, max_chars: int) -> str:
    """Extract the most relevant snippet from a document."""
    tokens = {
        w for w in re.findall(r"\b[a-z]{3,}\b", question.lower())
        if w not in _STOPWORDS
    }
    if not tokens:
        return content[:max_chars]

    lines = content.split("\n")
    scored_lines: list[tuple[int, int, str]] = []
    for i, line in enumerate(lines):
        score = _keyword_score(tokens, line.lower())
        if score > 0:
            scored_lines.append((score, i, line))

    if not scored_lines:
        return content[:max_chars]

    scored_lines.sort(key=lambda x: -x[0])
    center_idx = scored_lines[0][1]

    # Take a window around the best-scoring line
    start = max(0, center_idx - 30)
    end = min(len(lines), center_idx + 50)
    snippet = "\n".join(lines[start:end])
    return snippet[:max_chars]


def retrieve_context(question: str, hint_files: Optional[list[str]] = None) -> tuple[str, list[str]]:
    """Return (context_text, source_file_names) for the given question.

    Args:
        question: The question to retrieve context for.
        hint_files: Optional list of known source filenames (e.g. from dataset).

    Returns:
        Tuple of (concatenated context string, list of source file basenames).
    """
    all_files = _list_source_files()
    if not all_files:
        return "", []

    # If we have hint files, prioritise them
    if hint_files:
        data_dir = Path(TREASURY_DATA_DIR)
        hinted = [str(data_dir / f) for f in hint_files if (data_dir / f).exists()]
        remaining = [f for f in all_files if f not in hinted]
        candidates = hinted + remaining
    else:
        candidates = _date_prefilter(question, all_files)
        candidates = _rank_files(question, candidates)

    selected = candidates[:MAX_FILES]
    parts = []
    names = []
    for path in selected:
        content = _load_file(path)
        snippet = _extract_snippet(content, question, SNIPPET_CHARS)
        basename = Path(path).name
        parts.append(f"--- {basename} ---\n{snippet}")
        names.append(basename)

    return "\n\n".join(parts), names
