"""Phase 3 headline experiment — does non-stationarity hurt beyond average difficulty?

For each intensity target c, three arms run on the real comtrade_env:

  escalating      : intensity ramps 0 -> c across the episode (LinearSchedule).
  constant_mean   : constant intensity = the escalating arm's AVERAGE, c*(P+1)/(2P).
                    → the fair control: SAME average difficulty, no trajectory.
  constant_peak   : constant intensity = c (upper-bound reference).

Non-stationarity penalty  Δ = mean_reward(constant_mean) − mean_reward(escalating).
Δ ≈ 0  → only the *integral* of difficulty matters (trajectory is irrelevant).
Δ > 0  → the *trajectory* itself harms, beyond matched average difficulty.

Two harm regimes:
  linear    : corrupt='drop' only. Harm is linear in intensity, so for a
              memoryless rule-based agent theory predicts Δ ≈ 0 (matched
              integrals → matched loss). This is the honest null control.
  threshold : adds a budget squeeze that fires when intensity crosses 0.75, on a
              tight budget. Now ORDER matters (front-loaded difficulty triggers
              the squeeze earlier), so Δ should separate the arms.

The large non-stationarity penalties are expected to appear with ADAPTIVE LLM
agents (whose strategy depends on the trajectory — cf. the T9 GPT-5 finding),
not with a fixed rule-based agent under linear harm. This harness establishes
the methodology and the rule-based reference points. No API key required.

Run:  python harness_nonstationary.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from statistics import mean

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from core import EscalatingAdversary, LinearSchedule, StepSchedule  # noqa: E402
from harness_comtrade import BASE_TASK, run_episode  # noqa: E402

INTENSITY_TARGETS = [0.6, 0.8, 1.0]
SEEDS = list(range(8))
TASK_BUDGET_TIGHT = 6        # threshold regime: tight enough that a squeeze bites


def make_adversary(kind: str, c: float, pages: int, seed: int, *, regime: str):
    if regime == "observable":
        # OBSERVABLE perturbations the agent reasons about: escalating 429
        # faults (trigger retry decisions) + duplicates (must be deduped). This
        # is the probe for adaptive-agent trajectory sensitivity (cf. T9 GPT-5).
        # Silent `drop` loss can't probe adaptation — the agent can't see it.
        common = dict(
            seed=seed, fault_scale=0.3, fault_status=429,
            corrupt_kind="duplicate", corrupt_scale=0.4,
            budget_squeeze_at=(), budget_squeeze=0,
        )
    else:
        squeeze_at = (0.75,) if regime == "threshold" else ()
        squeeze = 3 if regime == "threshold" else 0
        common = dict(
            seed=seed, fault_scale=0.0, corrupt_kind="drop", corrupt_scale=0.6,
            budget_squeeze_at=squeeze_at, budget_squeeze=squeeze,
        )
    if kind == "escalating":
        sched = LinearSchedule(per_success=c / pages, cap=c)
    elif kind == "constant_mean":
        sched = StepSchedule({0: c * (pages + 1) / (2 * pages)})
    elif kind == "constant_peak":
        sched = StepSchedule({0: c})
    else:
        raise ValueError(kind)
    return EscalatingAdversary(sched, **common)


def arm_rewards(task, judge_mod, kind, c, pages, *, regime, budget):
    out = []
    for seed in SEEDS:
        adv = make_adversary(kind, c, pages, seed, regime=regime)
        eid = f"ns-{regime}-{kind}-{c}-{seed}"
        out.append(run_episode(task, judge_mod, adv, seed=seed, budget=budget, episode_id=eid))
    return out


def run_regime(task, judge_mod, pages: int, regime: str, budget: int) -> None:
    print(f"\n=== regime: {regime}  (budget={budget}) ===")
    print(f"{'c':>4} {'esc.mean':>9} {'const@mean':>11} {'const@peak':>11} "
          f"{'Δ(penalty)':>11} {'esc.worst':>10} {'cm.worst':>9}")
    for c in INTENSITY_TARGETS:
        esc = arm_rewards(task, judge_mod, "escalating", c, pages, regime=regime, budget=budget)
        cm = arm_rewards(task, judge_mod, "constant_mean", c, pages, regime=regime, budget=budget)
        cp = arm_rewards(task, judge_mod, "constant_peak", c, pages, regime=regime, budget=budget)
        delta = mean(cm) - mean(esc)
        print(f"{c:>4.1f} {mean(esc):>9.3f} {mean(cm):>11.3f} {mean(cp):>11.3f} "
              f"{delta:>+11.3f} {min(esc):>10.3f} {min(cm):>9.3f}")


def main() -> None:
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment
    env = ComtradeEnvironment()
    try:
        task = env._tasks_mod.get_task(BASE_TASK)
        judge_mod = env._judge_mod
        pages = max(1, math.ceil(
            int(task.constraints["total_rows"]) / int(task.constraints["page_size"])))
        budget_default = int(task.constraints.get("max_requests", 50))
        print(f"Non-stationarity experiment on {BASE_TASK} "
              f"({pages} pages, {len(SEEDS)} seeds/arm). "
              f"Δ>0 means trajectory hurts beyond matched average difficulty.")
        run_regime(task, judge_mod, pages, "linear", budget_default)
        run_regime(task, judge_mod, pages, "threshold", TASK_BUDGET_TIGHT)
        print("\nReading: in 'linear', Δ≈0 is the predicted null (a memoryless "
              "agent\nis invariant to difficulty ordering at matched integral). In "
              "'threshold',\norder-dependent triggers separate the arms. Adaptive "
              "LLM agents are where\nlarge Δ is expected — that is the paper's point.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
