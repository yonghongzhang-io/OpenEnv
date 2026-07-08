"""Domain-agnostic adversarial non-stationarity layer.

This module is the paper's core engine. It decouples three concerns:

  Schedule          — "how hard, as a function of agent progress" (the SHAPE
                       of the non-stationarity). Domain-agnostic.
  AdversaryPolicy   — "what intent to inject next" → a Perturbation.
                       Domain-agnostic; knows nothing about Comtrade.
  EnvironmentAdapter — "what that intent looks like in THIS environment"
                       (see adapters.py). Domain-specific.

The wrapper (AdversarialWrapper) ties them together at the agent⇄environment
boundary. Everything is seeded, so non-stationary != non-reproducible: the same
seed yields a bit-for-bit identical adversarial sequence, which is what makes
the multi-seed reliability metric (Phase 2) meaningful.

See DESIGN.md for the full rationale and the real-world grounding table.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from random import Random
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Data contracts (domain-agnostic)
# ---------------------------------------------------------------------------

@dataclass
class AgentProgress:
    """A domain-agnostic snapshot of agent progress, fed to the policy.

    `successes` is the escalation driver: the adversary gets harder *because*
    the agent is doing well, which is the core of the T9 "adaptive" idea and
    the reason it cannot be routed around by going slowly.
    """
    step: int = 0
    successes: int = 0
    failures: int = 0
    budget_used: int = 0
    budget_total: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Perturbation:
    """The policy's output: a domain-agnostic *intent* for the next interaction.

    An EnvironmentAdapter realizes this into concrete effects. `intensity` is
    carried through purely so the wrapper can log a per-step trace that the
    reliability metric consumes.
    """
    fault: Optional[str] = None            # "transient_error" | None
    fault_params: Dict[str, Any] = field(default_factory=dict)
    corrupt: Optional[str] = None          # "duplicate"|"reorder"|"noise"|"drop"|None
    corrupt_params: Dict[str, Any] = field(default_factory=dict)
    budget_delta: int = 0                  # <0 tighten, >0 loosen remaining budget
    latency_s: float = 0.0
    intensity: float = 0.0

    @property
    def is_noop(self) -> bool:
        return (
            self.fault is None
            and self.corrupt is None
            and self.budget_delta == 0
            and self.latency_s == 0.0
        )


def _derive_rng(seed: int, step: int) -> Random:
    """Deterministic per-step RNG so the adversarial sequence is reproducible."""
    h = hashlib.sha256(f"{seed}:{step}".encode()).hexdigest()
    return Random(int(h[:16], 16))


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# Schedules — the shape of the non-stationarity
# ---------------------------------------------------------------------------

class Schedule(ABC):
    """Maps agent progress to an escalation intensity in [0, 1]."""

    @abstractmethod
    def intensity(self, progress: AgentProgress) -> float: ...


class LinearSchedule(Schedule):
    """intensity = min(per_success * successes, cap). Generalizes T9 directly."""

    def __init__(self, per_success: float = 0.05, cap: float = 1.0):
        self.per_success = per_success
        self.cap = cap

    def intensity(self, progress: AgentProgress) -> float:
        return _clamp(self.per_success * progress.successes, 0.0, self.cap)


class StepSchedule(Schedule):
    """Piecewise-constant: intensity jumps at success-count thresholds.

    thresholds: {min_successes: intensity}, e.g. {0: 0.0, 3: 0.4, 6: 0.8}.
    """

    def __init__(self, thresholds: Dict[int, float]):
        # Sorted ascending so the highest crossed threshold wins.
        self._items = sorted(thresholds.items())

    def intensity(self, progress: AgentProgress) -> float:
        current = 0.0
        for thr, val in self._items:
            if progress.successes >= thr:
                current = val
        return _clamp(current)


class PlateauSchedule(Schedule):
    """Ramp linearly until `ramp_until` successes, then hold at `hold`."""

    def __init__(self, ramp_until: int = 5, hold: float = 1.0):
        self.ramp_until = max(1, ramp_until)
        self.hold = hold

    def intensity(self, progress: AgentProgress) -> float:
        frac = progress.successes / self.ramp_until
        return _clamp(min(frac, 1.0) * self.hold)


# ---------------------------------------------------------------------------
# Adversary policies — what intent to inject
# ---------------------------------------------------------------------------

class AdversaryPolicy(ABC):
    """Decides, from agent progress, how to perturb the next interaction."""

    @abstractmethod
    def perturb(self, progress: AgentProgress) -> Perturbation: ...

    def reset(self) -> None:
        """Clear per-episode state (override if stateful)."""


class NullAdversary(AdversaryPolicy):
    """No perturbation. Used as the STATIC baseline arm of the A/B protocol."""

    def perturb(self, progress: AgentProgress) -> Perturbation:
        return Perturbation()


class EscalatingAdversary(AdversaryPolicy):
    """Reference policy: probability/severity of perturbations grows with the
    schedule's intensity. Seeded and stateless except for budget-squeeze
    bookkeeping (which thresholds already fired this episode).

    Args:
        schedule:       maps progress → intensity in [0,1].
        seed:           episode seed; the per-step RNG derives from it.
        fault_base:     baseline fault probability at intensity 0.
        fault_scale:    additional fault probability at intensity 1.
        fault_status:   HTTP-ish status for transient_error faults.
        corrupt_kind:   which observation corruption to escalate.
        corrupt_scale:  corruption rate at intensity 1 (rate = scale*i, capped).
        budget_squeeze_at:  intensities at which to tighten the budget once.
        budget_squeeze:     requests removed per squeeze (negative budget_delta).
        latency_scale:  injected latency seconds at intensity 1.
    """

    def __init__(
        self,
        schedule: Schedule,
        *,
        seed: int = 0,
        fault_base: float = 0.0,
        fault_scale: float = 0.3,
        fault_status: int = 429,
        corrupt_kind: str = "duplicate",
        corrupt_scale: float = 0.4,
        budget_squeeze_at: tuple = (),
        budget_squeeze: int = 0,
        latency_scale: float = 0.0,
    ):
        self.schedule = schedule
        self.seed = seed
        self.fault_base = fault_base
        self.fault_scale = fault_scale
        self.fault_status = fault_status
        self.corrupt_kind = corrupt_kind
        self.corrupt_scale = corrupt_scale
        self.budget_squeeze_at = tuple(sorted(budget_squeeze_at))
        self.budget_squeeze = budget_squeeze
        self.latency_scale = latency_scale
        self._fired_squeezes: set = set()

    def reset(self) -> None:
        self._fired_squeezes = set()

    def perturb(self, progress: AgentProgress) -> Perturbation:
        i = _clamp(self.schedule.intensity(progress))
        rng = _derive_rng(self.seed, progress.step)

        fault, fault_params = None, {}
        p_fault = _clamp(self.fault_base + self.fault_scale * i)
        if p_fault > 0 and rng.random() < p_fault:
            fault, fault_params = "transient_error", {"status": self.fault_status}

        corrupt, corrupt_params = None, {}
        if i > 0 and self.corrupt_scale > 0:
            corrupt = self.corrupt_kind
            corrupt_params = {"rate": _clamp(self.corrupt_scale * i, 0.0, 0.9)}

        budget_delta = 0
        for thr in self.budget_squeeze_at:
            if i >= thr and thr not in self._fired_squeezes:
                self._fired_squeezes.add(thr)
                budget_delta -= self.budget_squeeze

        return Perturbation(
            fault=fault,
            fault_params=fault_params,
            corrupt=corrupt,
            corrupt_params=corrupt_params,
            budget_delta=budget_delta,
            latency_s=self.latency_scale * i,
            intensity=i,
        )


# ---------------------------------------------------------------------------
# Environment adapter — realize a Perturbation in a concrete environment
# ---------------------------------------------------------------------------

@dataclass
class AdapterResult:
    """Outcome of realizing a Perturbation against one observation."""
    observation: Any                 # possibly-modified observation
    fault_raised: Optional[int] = None   # status code if a transient fault fired
    notes: Dict[str, Any] = field(default_factory=dict)


class EnvironmentAdapter(ABC):
    """Realizes a domain-agnostic Perturbation as concrete effects in one
    environment. This is the only domain-specific piece; one subclass per env
    (ComtradeAdapter, CodingAdapter, BrowserGymAdapter, ...)."""

    @abstractmethod
    def realize(
        self, perturbation: Perturbation, observation: Any, *, rng: Random
    ) -> AdapterResult: ...


# ---------------------------------------------------------------------------
# Wrapper — ties progress + policy + adapter together at the boundary
# ---------------------------------------------------------------------------

class AdversarialWrapper:
    """Wraps the agent⇄environment observation boundary.

    Per interaction it (1) updates AgentProgress, (2) asks the policy for a
    Perturbation, (3) realizes it via the adapter, and (4) records the
    intensity/perturbation trace for the reliability metric. Budget squeezes
    mutate the tracked budget so they bite at the environment level.
    """

    def __init__(
        self,
        policy: AdversaryPolicy,
        adapter: EnvironmentAdapter,
        *,
        seed: int = 0,
        budget_total: int = 0,
    ):
        self.policy = policy
        self.adapter = adapter
        self.seed = seed
        self._budget_total = budget_total
        self.progress = AgentProgress(budget_total=budget_total)
        self.trace: list = []

    def reset(self, budget_total: Optional[int] = None) -> None:
        if budget_total is not None:
            self._budget_total = budget_total
        self.progress = AgentProgress(budget_total=self._budget_total)
        self.policy.reset()
        self.trace = []

    def on_observation(self, raw_observation: Any, *, productive: bool = True) -> AdapterResult:
        """Process one observation. `productive` marks whether the agent's last
        action made real progress (drives escalation)."""
        self.progress.step += 1
        if productive:
            self.progress.successes += 1
        self.progress.budget_used += 1

        pert = self.policy.perturb(self.progress)
        if pert.budget_delta:
            self.progress.budget_total = max(0, self.progress.budget_total + pert.budget_delta)

        rng = _derive_rng(self.seed, self.progress.step)
        result = self.adapter.realize(pert, raw_observation, rng=rng)
        if result.fault_raised is not None:
            self.progress.successes = max(0, self.progress.successes - 1)  # a fault is not progress
            self.progress.failures += 1

        self.trace.append(replace(pert))
        return result

    def on_passthrough(self, *, failure: bool = True) -> None:
        """Account for a request whose response is passed through unperturbed
        (an env-level fault or error): it consumes budget — real APIs bill 429s
        against the caller's quota — and counts as a failure, never a success,
        so it does not drive escalation. No perturbation is realized on top of
        it (no double-faulting)."""
        self.progress.step += 1
        self.progress.budget_used += 1
        if failure:
            self.progress.failures += 1

    @property
    def budget_remaining(self) -> int:
        return max(0, self.progress.budget_total - self.progress.budget_used)
