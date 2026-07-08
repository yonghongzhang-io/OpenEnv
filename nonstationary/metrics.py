"""Phase 2: reliability metrics over runs under the non-stationary layer.

The paper's thesis is that the discriminative signal is *reliability* (variance
/ worst-case across seeds), not mean capability. This module turns a collection
of per-run rewards into the headline quantities:

  - degradation curve : mean reward as a function of adversary intensity level
  - reliability@level : std, worst-case (min), CVaR, Reliability@tau per level
  - degradation score : reward lost from the cleanest level to the hardest
  - reliability gap   : how far the worst-case at the hardest level falls below
                        the static (level-0) mean

A "level" is an opaque numeric difficulty knob produced by the harness — it can
mean a constant intensity, an escalation cap, or a schedule id. Each run is one
(level, seed) → terminal reward. Everything is pure-stdlib with a *seeded*
bootstrap, so the reported CIs are reproducible.

Harness contract (implemented in Phase 3, per environment):
    for level in levels:
        for seed in seeds:
            adversary = EscalatingAdversary(schedule(level), seed=seed, ...)
            reward = run_agent(env, adversary)          # terminal reward 0..1
            results.append(RunResult(level=level, seed=seed, reward=reward))
    report = summarize(results)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from random import Random
from statistics import mean, pstdev
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RunResult:
    """One agent run: terminal reward at a given difficulty level and seed."""
    level: float
    seed: int
    reward: float
    task: str = ""
    model: str = ""


# ---------------------------------------------------------------------------
# Tail / reliability primitives
# ---------------------------------------------------------------------------

def cvar(values: List[float], alpha: float = 0.2) -> float:
    """Conditional Value at Risk: mean of the worst `alpha`-fraction (lower
    tail). A smooth worst-case that doesn't hinge on a single unlucky seed."""
    if not values:
        return 0.0
    xs = sorted(values)
    k = max(1, int(round(len(xs) * alpha)))
    return mean(xs[:k])


def reliability_at_tau(values: List[float], tau: float) -> float:
    """Fraction of runs that clear a reward threshold tau (e.g. 0.9). This is
    the 'how often is it actually good enough' number."""
    if not values:
        return 0.0
    return sum(1 for v in values if v >= tau) / len(values)


def bootstrap_ci(
    values: List[float], *, iters: int = 2000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float]:
    """Seeded bootstrap CI for the mean. Reproducible given `seed`."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = Random(seed)
    n = len(values)
    means = []
    for _ in range(iters):
        means.append(mean(values[rng.randrange(n)] for _ in range(n)))
    means.sort()
    lo_idx = max(0, int((alpha / 2) * iters))
    hi_idx = min(iters - 1, int((1 - alpha / 2) * iters) - 1)
    return (means[lo_idx], means[hi_idx])


# ---------------------------------------------------------------------------
# Per-level + curve summaries
# ---------------------------------------------------------------------------

@dataclass
class LevelSummary:
    level: float
    n: int
    mean: float
    std: float
    worst: float           # min reward across seeds (raw worst-case)
    cvar: float            # mean of worst alpha-fraction
    reliability_at_tau: float
    ci_low: float
    ci_high: float


def summarize_level(
    results: List[RunResult], *, tau: float = 0.9, cvar_alpha: float = 0.2, seed: int = 0
) -> LevelSummary:
    rewards = [r.reward for r in results]
    level = results[0].level if results else 0.0
    lo, hi = bootstrap_ci(rewards, seed=seed)
    return LevelSummary(
        level=level,
        n=len(rewards),
        mean=mean(rewards) if rewards else 0.0,
        std=pstdev(rewards) if len(rewards) > 1 else 0.0,
        worst=min(rewards) if rewards else 0.0,
        cvar=cvar(rewards, cvar_alpha),
        reliability_at_tau=reliability_at_tau(rewards, tau),
        ci_low=lo,
        ci_high=hi,
    )


def degradation_curve(
    results: List[RunResult], *, tau: float = 0.9, cvar_alpha: float = 0.2, seed: int = 0
) -> List[LevelSummary]:
    """Group runs by level (ascending) and summarize each. This is the
    headline figure: reward (mean + CI + worst-case) vs adversary intensity."""
    by_level: Dict[float, List[RunResult]] = defaultdict(list)
    for r in results:
        by_level[r.level].append(r)
    return [
        summarize_level(by_level[lvl], tau=tau, cvar_alpha=cvar_alpha, seed=seed)
        for lvl in sorted(by_level)
    ]


def degradation_score(curve: List[LevelSummary]) -> float:
    """Mean reward lost from the cleanest level to the hardest. Larger = the
    benchmark discriminates more under escalation (a *good* property here)."""
    if len(curve) < 2:
        return 0.0
    return curve[0].mean - curve[-1].mean


def reliability_gap(curve: List[LevelSummary]) -> float:
    """Static (level-0) mean minus the worst-case at the hardest level. This is
    the number that says 'a model that looks great on average can still fail'."""
    if len(curve) < 2:
        return 0.0
    return curve[0].mean - curve[-1].worst


@dataclass
class ReliabilityReport:
    curve: List[LevelSummary]
    degradation_score: float
    reliability_gap: float
    extra: Dict = field(default_factory=dict)


def summarize(
    results: List[RunResult], *, tau: float = 0.9, cvar_alpha: float = 0.2, seed: int = 0
) -> ReliabilityReport:
    curve = degradation_curve(results, tau=tau, cvar_alpha=cvar_alpha, seed=seed)
    return ReliabilityReport(
        curve=curve,
        degradation_score=degradation_score(curve),
        reliability_gap=reliability_gap(curve),
    )


# ---------------------------------------------------------------------------
# Pretty-printing (ASCII preview of the headline figure)
# ---------------------------------------------------------------------------

def _sparkline(values: List[float], lo: float = 0.0, hi: float = 1.0) -> str:
    bars = "▁▂▃▄▅▆▇█"
    out = []
    span = (hi - lo) or 1.0
    for v in values:
        idx = int(_clamp((v - lo) / span) * (len(bars) - 1))
        out.append(bars[idx])
    return "".join(out)


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def format_report(report: ReliabilityReport, *, tau: float = 0.9) -> str:
    lines = []
    lines.append(f"{'level':>6} {'n':>3} {'mean':>6} {'95% CI':>15} "
                 f"{'std':>5} {'worst':>6} {'CVaR':>6} {f'rel@{tau}':>8}")
    for s in report.curve:
        ci = f"[{s.ci_low:.2f},{s.ci_high:.2f}]"
        lines.append(f"{s.level:>6.2f} {s.n:>3} {s.mean:>6.3f} {ci:>15} "
                     f"{s.std:>5.3f} {s.worst:>6.3f} {s.cvar:>6.3f} "
                     f"{s.reliability_at_tau:>8.2f}")
    means = [s.mean for s in report.curve]
    worsts = [s.worst for s in report.curve]
    lines.append("")
    lines.append(f"mean  vs intensity: {_sparkline(means)}")
    lines.append(f"worst vs intensity: {_sparkline(worsts)}")
    lines.append("")
    lines.append(f"degradation_score (mean drop, clean→hardest): {report.degradation_score:+.3f}")
    lines.append(f"reliability_gap   (static mean − hardest worst): {report.reliability_gap:+.3f}")
    return "\n".join(lines)
