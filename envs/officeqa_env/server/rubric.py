"""Rubric for OfficeQA reward computation.

Scoring tiers (applied in order, first match wins):
    1.0  — Exact string match after normalization
    0.8  — Numeric values within 1% of each other (after unit scaling)
    0.6  — Token-level F1 ≥ 0.7 (partial credit for multi-word answers)
    0.3  — Token-level F1 ≥ 0.4 (minimal partial credit)
    0.0  — No significant overlap

Difficulty weighting:
    The reward is returned as-is regardless of difficulty — the raw rubric
    score is difficulty-agnostic so that RL training signals stay comparable
    across episodes.  Downstream metrics can weight by difficulty if desired.

Unit normalisation:
    Numeric answers that include unit words (thousand / million / billion /
    trillion) are scaled before comparison so that "2.6 billion" and
    "2,600,000,000" are considered equivalent within 1%.

Edge cases handled:
    - Empty / None predictions → 0.0
    - "N/A", "n/a", "-", "–" → treated as the literal string (not special)
    - Percentage sign: replaced with " percent" before normalization
    - Dollar sign: stripped
    - Commas (thousands separators): stripped
    - Multiple whitespace runs: collapsed
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Optional

from openenv.core.rubrics.base import Rubric


# ---------------------------------------------------------------------------
# Text normalisation helpers
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    """Lowercase, strip punctuation artifacts, normalise whitespace.

    Specifically:
    - Strips leading/trailing whitespace
    - Lowercases
    - Removes ``$`` and ``,`` (thousands separator)
    - Replaces ``%`` with `` percent``
    - Collapses runs of whitespace to a single space
    """
    text = text.strip().lower()
    text = text.replace("$", "").replace(",", "")
    text = re.sub(r"%", " percent", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _to_decimal(text: str) -> Optional[Decimal]:
    """Extract the first numeric value from a string, or return None."""
    # Remove everything except digits, decimal point, and leading minus
    cleaned = re.sub(r"[^0-9.\-]", "", text.replace(",", ""))
    if not cleaned or cleaned in (".", "-"):
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


_UNIT_SCALES: dict[str, Decimal] = {
    "trillion":  Decimal("1e12"),
    "billion":   Decimal("1e9"),
    "million":   Decimal("1e6"),
    "thousand":  Decimal("1e3"),
}

# Separate patterns for spelled-out units (word boundary required)
# and abbreviations (may follow directly after a digit)
_SPELLED_UNIT_RE = re.compile(
    r"\b(trillion|billion|million|thousand)\b",
    re.IGNORECASE,
)

_ABBREV_SCALES: dict[str, Decimal] = {
    "t": Decimal("1e12"),
    "b": Decimal("1e9"),
    "m": Decimal("1e6"),
    "k": Decimal("1e3"),
}

# Match abbreviations that follow a digit (e.g. "42k", "2.6b", "5m")
_ABBREV_UNIT_RE = re.compile(r"(\d)([tbmk])\b", re.IGNORECASE)



def _apply_unit_scale(text: str, value: Decimal) -> Decimal:
    """Multiply ``value`` by the first unit word/abbreviation found in ``text``.

    Handles both spelled-out units ("2.6 billion") and digit-attached
    abbreviations ("42k", "5m", "2.6b").
    """
    # Check spelled-out units first (higher priority)
    m = _SPELLED_UNIT_RE.search(text)
    if m:
        return value * _UNIT_SCALES[m.group(1).lower()]
    # Check abbreviations attached to digits (e.g. "42k" → k follows "2")
    m2 = _ABBREV_UNIT_RE.search(text)
    if m2:
        return value * _ABBREV_SCALES[m2.group(2).lower()]
    return value



# ---------------------------------------------------------------------------
# Token-level F1 (partial credit)
# ---------------------------------------------------------------------------

_ANSWER_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "of", "in", "on", "at", "to", "for", "and", "or", "with",
}


def _tokenize(text: str) -> list[str]:
    """Split into lowercase alphanum tokens, excluding stopwords."""
    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())
    return [t for t in tokens if t not in _ANSWER_STOPWORDS]


def _token_f1(pred: str, gold: str) -> float:
    """Compute token-level F1 between two normalised strings."""
    pred_tokens = _tokenize(pred)
    gold_tokens = _tokenize(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    common = pred_set & gold_set
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------

class ExactMatchRubric(Rubric):
    """Multi-tier reward rubric for OfficeQA.

    Scoring tiers (checked in order — first match wins):
        1.0  — exact string match (after normalization)
        0.8  — numeric near-match (within 1%, with unit scaling)
        0.6  — token F1 ≥ 0.7 (strong partial overlap)
        0.3  — token F1 ≥ 0.4 (weak partial overlap)
        0.0  — no significant overlap

    Example:
        >>> rubric = ExactMatchRubric()
        >>> from openenv.core.env_server.types import Action, Observation
        >>> # Exact match
        >>> class A(Action): answer: str
        >>> class O(Observation): correct_answer: str
        >>> rubric(A(answer="2,602"), O(correct_answer="2,602"))
        1.0
        >>> # Numeric near-match
        >>> rubric(A(answer="2.6 billion"), O(correct_answer="2,600,000,000"))
        0.8
    """

    def forward(self, action, observation) -> float:  # type: ignore[override]
        predicted: str = getattr(action, "answer", "") or ""
        ground_truth: Optional[str] = getattr(observation, "correct_answer", None)

        if not ground_truth or not predicted:
            return 0.0

        pred_norm = _normalize(predicted)
        gt_norm = _normalize(ground_truth)

        # Tier 1: exact string match
        if pred_norm == gt_norm:
            return 1.0

        # Tier 2: numeric near-match (within 1%, with unit scaling)
        pred_val = _to_decimal(pred_norm)
        gt_val = _to_decimal(gt_norm)
        if pred_val is not None and gt_val is not None and gt_val != 0:
            pred_scaled = _apply_unit_scale(predicted, pred_val)
            gt_scaled = _apply_unit_scale(ground_truth, gt_val)
            if gt_scaled != 0:
                ratio = abs(pred_scaled - gt_scaled) / abs(gt_scaled)
                if ratio <= Decimal("0.01"):
                    return 0.8

        # Tier 3 & 4: token-level F1 partial credit
        f1 = _token_f1(pred_norm, gt_norm)
        if f1 >= 0.7:
            return 0.6
        if f1 >= 0.4:
            return 0.3

        return 0.0
