"""Tests for the reliability metrics (Phase 2)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import (  # noqa: E402
    RunResult,
    bootstrap_ci,
    cvar,
    degradation_curve,
    degradation_score,
    reliability_at_tau,
    reliability_gap,
    summarize,
    summarize_level,
)


# --- Tail primitives -------------------------------------------------------

def test_cvar_is_lower_tail_mean():
    # worst 20% of [0..9] is just {0} → 0.0
    assert cvar([float(i) for i in range(10)], alpha=0.2) == 0.5  # round(10*0.2)=2 → mean(0,1)
    assert cvar([1.0, 1.0, 1.0], alpha=0.5) == 1.0
    assert cvar([], 0.2) == 0.0


def test_reliability_at_tau():
    vals = [0.95, 0.92, 0.5, 0.99, 0.1]
    assert reliability_at_tau(vals, 0.9) == 3 / 5
    assert reliability_at_tau([], 0.9) == 0.0


def test_bootstrap_ci_deterministic_and_brackets_mean():
    vals = [0.2, 0.4, 0.6, 0.8, 1.0]
    a = bootstrap_ci(vals, seed=123)
    b = bootstrap_ci(vals, seed=123)
    assert a == b, "same seed → identical CI"
    lo, hi = a
    assert lo <= 0.6 <= hi, "CI should bracket the sample mean (0.6)"

    one = bootstrap_ci([0.5], seed=1)
    assert one == (0.5, 0.5)


# --- Curve + scores --------------------------------------------------------

def _decaying_results():
    """A model whose reward decays with level and whose variance grows —
    the 'capability ok on average, reliability collapses' story."""
    results = []
    for level in (0.0, 0.5, 1.0):
        for seed in range(8):
            # deterministic, decreasing mean, increasing spread
            base = 1.0 - 0.4 * level
            spread = 0.05 + 0.5 * level
            jitter = ((seed % 4) - 1.5) / 1.5 * spread  # in [-spread, +spread]
            results.append(RunResult(level=level, seed=seed, reward=max(0.0, min(1.0, base + jitter))))
    return results


def test_degradation_curve_sorted_and_grouped():
    curve = degradation_curve(_decaying_results())
    assert [s.level for s in curve] == [0.0, 0.5, 1.0]
    assert all(s.n == 8 for s in curve)


def test_degradation_curve_shows_decay_and_spread():
    curve = degradation_curve(_decaying_results())
    means = [s.mean for s in curve]
    stds = [s.std for s in curve]
    assert means[0] > means[-1], "mean reward must fall as level rises"
    assert stds[-1] > stds[0], "variance must grow as level rises (reliability story)"


def test_degradation_score_positive_when_decaying():
    curve = degradation_curve(_decaying_results())
    assert degradation_score(curve) > 0.0


def test_reliability_gap_exceeds_mean_drop_when_variance_grows():
    curve = degradation_curve(_decaying_results())
    # worst-case at hardest level falls further than the mean → gap > score
    assert reliability_gap(curve) >= degradation_score(curve)


def test_summarize_endtoend():
    report = summarize(_decaying_results(), tau=0.9)
    assert len(report.curve) == 3
    assert report.degradation_score > 0
    # static level should be the most reliable@0.9
    assert report.curve[0].reliability_at_tau >= report.curve[-1].reliability_at_tau


def test_single_level_scores_are_zero():
    one = [RunResult(level=0.0, seed=s, reward=0.9) for s in range(5)]
    report = summarize(one)
    assert report.degradation_score == 0.0
    assert report.reliability_gap == 0.0
