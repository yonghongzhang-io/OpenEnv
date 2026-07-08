"""Demo: why reliability (not mean) is the discriminative signal.

Three synthetic model archetypes are evaluated across intensity levels x seeds.
The 'reliable' and 'fragile' models are tuned to have NEARLY IDENTICAL mean
degradation — but the fragile one's worst-case collapses (the Llama-T9-bimodal
story). A mean-only leaderboard cannot tell them apart; reliability_gap can.

Run:  python demo_metrics.py   (from the nonstationary/ directory)
"""

from __future__ import annotations

import os
import sys
from random import Random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metrics import RunResult, format_report, summarize

LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = list(range(12))


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def reliable(level: float, rng: Random) -> float:
    """High mean, tight spread that grows only mildly. Frontier-execution model."""
    return _clamp(0.98 - 0.30 * level + rng.gauss(0, 0.02 + 0.05 * level))


def fragile(level: float, rng: Random) -> float:
    """Same mean trend as `reliable`, but bimodal at high intensity: most seeds
    fine, some collapse to near-zero. Mean ≈ reliable; worst-case ≠."""
    if level >= 0.5 and rng.random() < 0.25 * level:
        return _clamp(rng.gauss(0.05, 0.05))          # collapse mode
    # compensate the rare collapses so the MEAN stays close to `reliable`
    return _clamp(0.995 - 0.245 * level + rng.gauss(0, 0.02))


def weak(level: float, rng: Random) -> float:
    """Lower throughout — the honest 'just not as good' model."""
    return _clamp(0.80 - 0.45 * level + rng.gauss(0, 0.08))


def evaluate(name: str, model) -> None:
    results = []
    for level in LEVELS:
        for seed in SEEDS:
            rng = Random(hash((name, level, seed)) & 0xFFFFFFFF)
            results.append(RunResult(level=level, seed=seed, reward=model(level, rng)))
    report = summarize(results, tau=0.9)
    print(f"\n=== {name} ===")
    print(format_report(report, tau=0.9))


def main() -> None:
    print("Reliability metric demo — 3 archetypes, 5 levels x 12 seeds.")
    evaluate("reliable (frontier-execution)", reliable)
    evaluate("fragile  (bimodal collapse)", fragile)
    evaluate("weak     (uniformly lower)", weak)
    print(
        "\nTakeaway: 'reliable' and 'fragile' sit in the same mean ballpark, but\n"
        "'fragile' has ~7x the std at high intensity, a worst-case that collapses\n"
        "to ~0 (sparkline vv_..), and a far larger reliability_gap. A leaderboard\n"
        "that ranks on mean (or even mean+CI) understates that. The gap, worst-\n"
        "case, and Reliability@tau are the paper's headline signal."
    )


if __name__ == "__main__":
    main()
