"""Rubric for OfficeQA reward computation.

Uses exact-match scoring adapted from the purple agent's postprocessing logic.
Partial credit is awarded for numerically close answers.
"""

import re
from decimal import Decimal, InvalidOperation

from openenv.core.rubrics.base import Rubric


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation/whitespace, remove $ and commas."""
    text = text.strip().lower()
    text = text.replace("$", "").replace(",", "").replace("%", " percent").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _to_decimal(text: str) -> Decimal | None:
    cleaned = re.sub(r"[^0-9.\-]", "", text.replace(",", ""))
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _apply_unit_scale(text: str, value: Decimal) -> Decimal:
    lower = text.lower()
    scales = {
        "trillion": Decimal("1e12"),
        "billion": Decimal("1e9"),
        "million": Decimal("1e6"),
        "thousand": Decimal("1e3"),
    }
    for word, scale in scales.items():
        if word in lower:
            return value * scale
    return value


class ExactMatchRubric(Rubric):
    """Reward rubric for OfficeQA exact-match scoring.

    Scoring:
      1.0  — exact string match after normalization
      0.8  — numeric values within 1% of each other
      0.0  — otherwise
    """

    def forward(self, action, observation) -> float:
        predicted = getattr(action, "answer", "")
        ground_truth = getattr(observation, "correct_answer", None)

        if not ground_truth or not predicted:
            return 0.0

        pred_norm = _normalize(predicted)
        gt_norm = _normalize(ground_truth)

        # Exact match
        if pred_norm == gt_norm:
            return 1.0

        # Numeric near-match (within 1%)
        pred_val = _to_decimal(pred_norm)
        gt_val = _to_decimal(gt_norm)

        if pred_val is not None and gt_val is not None and gt_val != 0:
            pred_scaled = _apply_unit_scale(predicted, pred_val)
            gt_scaled = _apply_unit_scale(ground_truth, gt_val)
            if gt_scaled != 0:
                ratio = abs(pred_scaled - gt_scaled) / abs(gt_scaled)
                if ratio <= Decimal("0.01"):
                    return 0.8

        return 0.0
