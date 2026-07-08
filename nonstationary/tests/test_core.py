"""Tests for the domain-agnostic adversary layer (Phase 1 prototype).

Lock in the four properties the paper relies on: escalation monotonicity,
reproducibility (same seed → same sequence), correct adapter realization, and
clean per-episode reset.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters import ComtradeAdapter  # noqa: E402
from core import (  # noqa: E402
    AdversarialWrapper,
    AgentProgress,
    EscalatingAdversary,
    LinearSchedule,
    NullAdversary,
    Perturbation,
    StepSchedule,
    _derive_rng,
)


def _page(n=10, page=1):
    rows = [
        {"year": 2020, "reporter": "276", "partner": "156", "flow": "X", "hs": "84",
         "tradeValue": 100 + i, "netWeight": 5, "qty": 1, "record_id": f"r-{page}-{i}"}
        for i in range(n)
    ]
    return {"rows": rows, "page": page, "has_more": True}


# --- Schedules -------------------------------------------------------------

def test_linear_intensity_monotonic():
    sched = LinearSchedule(per_success=0.1, cap=1.0)
    prev = -1.0
    for s in range(0, 15):
        i = sched.intensity(AgentProgress(successes=s))
        assert i >= prev, "intensity must be non-decreasing in successes"
        assert 0.0 <= i <= 1.0
        prev = i
    assert sched.intensity(AgentProgress(successes=100)) == 1.0  # capped


def test_step_schedule_jumps():
    sched = StepSchedule({0: 0.0, 3: 0.4, 6: 0.8})
    assert sched.intensity(AgentProgress(successes=2)) == 0.0
    assert sched.intensity(AgentProgress(successes=3)) == 0.4
    assert sched.intensity(AgentProgress(successes=7)) == 0.8


# --- Reproducibility -------------------------------------------------------

def test_same_seed_identical_sequence():
    def trace(seed):
        pol = EscalatingAdversary(LinearSchedule(0.2), seed=seed, fault_scale=0.8)
        out = []
        for step in range(1, 12):
            p = pol.perturb(AgentProgress(step=step, successes=step))
            out.append((round(p.intensity, 4), p.fault))
        return out

    assert trace(42) == trace(42), "same seed must yield identical perturbations"


def test_different_seed_differs():
    assert _derive_rng(1, 3).random() != _derive_rng(2, 3).random()


# --- Adapter realization ---------------------------------------------------

def test_adapter_injects_duplicates_at_high_intensity():
    adapter = ComtradeAdapter(totals_at=2.0)  # disable totals to isolate dups
    pert = Perturbation(corrupt="duplicate", corrupt_params={"rate": 0.5}, intensity=0.9)
    res = adapter.realize(pert, _page(n=10), rng=_derive_rng(7, 1))
    rows = [r for r in res.observation["rows"] if not r.get("is_total")]
    uniq = len({r["record_id"] for r in rows})
    assert uniq < len(rows), "duplicate corruption must reduce unique rows"


def test_adapter_surfaces_transient_fault():
    adapter = ComtradeAdapter()
    pert = Perturbation(fault="transient_error", fault_params={"status": 429}, intensity=0.5)
    res = adapter.realize(pert, _page(), rng=_derive_rng(1, 1))
    assert res.fault_raised == 429
    assert res.observation.get("rows") == []


def test_adapter_injects_totals_above_threshold():
    adapter = ComtradeAdapter(totals_at=0.5)
    pert = Perturbation(intensity=0.6)
    res = adapter.realize(pert, _page(), rng=_derive_rng(1, 1))
    assert any(r.get("is_total") for r in res.observation["rows"])
    # And NOT below threshold:
    res2 = adapter.realize(Perturbation(intensity=0.3), _page(), rng=_derive_rng(1, 1))
    assert not any(r.get("is_total") for r in res2.observation["rows"])


# --- Policy / wrapper state ------------------------------------------------

def test_null_adversary_is_noop():
    p = NullAdversary().perturb(AgentProgress(step=5, successes=5))
    assert p.is_noop


def test_budget_squeeze_fires_once_then_resets():
    pol = EscalatingAdversary(
        LinearSchedule(1.0), seed=0, fault_scale=0.0, corrupt_scale=0.0,
        budget_squeeze_at=(0.5,), budget_squeeze=5,
    )
    # successes=1 → intensity 1.0 ≥ 0.5 → squeeze fires once
    p1 = pol.perturb(AgentProgress(step=1, successes=1))
    p2 = pol.perturb(AgentProgress(step=2, successes=2))
    assert p1.budget_delta == -5 and p2.budget_delta == 0, "squeeze must fire only once"
    pol.reset()
    p3 = pol.perturb(AgentProgress(step=1, successes=1))
    assert p3.budget_delta == -5, "reset must re-arm the squeeze"


def test_wrapper_escalates_and_tightens_budget():
    adapter = ComtradeAdapter(totals_at=0.5)
    pol = EscalatingAdversary(
        LinearSchedule(per_success=0.25), seed=42, fault_scale=0.0,
        corrupt_scale=0.4, budget_squeeze_at=(0.5,), budget_squeeze=4,
    )
    w = AdversarialWrapper(pol, adapter, seed=42, budget_total=20)
    w.reset(budget_total=20)
    intensities = []
    for page in range(1, 6):
        w.on_observation(_page(page=page), productive=True)
        intensities.append(w.trace[-1].intensity)
    assert intensities == sorted(intensities), "intensity must be non-decreasing"
    assert w.progress.budget_total < 20, "budget squeeze must have tightened the budget"
    assert len(w.trace) == 5
