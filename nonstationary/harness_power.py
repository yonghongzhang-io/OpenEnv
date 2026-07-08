"""Power / MDE analysis for the escalating-vs-matched-mean A/B (Claim B).

WHY THIS EXISTS
---------------
The paper's reframe leans on Claim B: *escalating* non-stationarity degrades an
agent MORE than a *constant* stress of the SAME average intensity. Every LLM A/B
run so far is null AND n=3, so we cannot tell "B is false" from "the test had no
power." Before spending frontier-API money we must know: IF a real model has a
fragility of size X, how many seeds does the matched-mean test need to detect it?

This harness answers that with a TRANSPARENT synthetic data-generating process
(DGP) — it is a methodological power study, NOT a claim about real models. It
uses the EXACT decision rule the real harness uses (paired bootstrap CI on the
per-seed deltas excludes 0), so the power numbers transfer.

THE DGP (and why it isolates Claim B)
-------------------------------------
An episode is P steps. The adversary intensity per step is:
    escalating    : i_t = c * t / P            (ramps 0 -> c; mean = c*(P+1)/(2P))
    constant_mean : i_t = c * (P+1) / (2P)      (the escalating arm's average)
Per intact step the agent succeeds w.p. (1 - beta*i_t). `beta` is a LINEAR
nuisance: it lowers reward identically in both arms (matched means) so it CANNOT
by itself create a delta. The ONLY thing that can separate the arms is a
nonlinearity in the intensity->harm map. We add one explicit, interpretable
mechanism — a path-dependent THRESHOLD collapse:
    if i_t > tau:  with prob kappa the agent DERAILS (sticky) -> all remaining
    steps succeed at a residual rate (derail_factor x base).

  * tau >= c (peak)            -> neither arm ever crosses tau -> Δ≈0. This is
                                  the SIZE check / negative control: a correct
                                  test must NOT cry wolf here.
  * mean < tau < c             -> only the escalating arm's late steps cross tau,
                                  so only it derails -> Δ>0. This is exactly the
                                  regime in which Claim B is true, and `kappa`
                                  tunes the effect size.

OUTPUT
------
For each fragility config: the large-sample true Δ, then power = P(CI excludes 0)
at n in {3,5,8,12,20,30,50}, plus the realized false-positive rate at the
negative control. The headline number is the smallest n reaching ~80% power for
a plausible effect — the seed budget for the real run.

Run:  PYTHONPATH=. python harness_power.py
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean, pstdev


def _seeded_rng(*parts) -> Random:
    """Deterministic RNG from arbitrary parts (sha256, no hash randomization)."""
    h = hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()
    return Random(int(h[:16], 16))

from metrics import bootstrap_ci  # same CI used by the real paired test

_HERE = Path(__file__).resolve().parent
RESULTS = _HERE / "results_power.json"

# --- experiment knobs ---
PAGES = 5                       # T2_multi_page has 5 pages
C = 1.0                         # peak intensity of the escalating arm
BETA = 0.10                     # linear nuisance sensitivity (cancels at matched mean)
DERAIL_FACTOR = 0.25            # residual success multiplier after a collapse
N_GRID = [3, 5, 8, 12, 20, 30, 50]
N_REPL = 400                    # Monte-Carlo experiments per (config, n)
BOOT_ITERS = 400                # bootstrap iterations inside the decision rule
TRUE_DELTA_SIMS = 20000         # large-sample estimate of the true effect


def _intensities(arm: str) -> list[float]:
    if arm == "escalating":
        return [C * t / PAGES for t in range(1, PAGES + 1)]
    if arm == "constant_mean":
        return [C * (PAGES + 1) / (2 * PAGES)] * PAGES
    raise ValueError(arm)


def _episode_reward(arm: str, tau: float, kappa: float, rng: Random) -> float:
    """One synthetic episode reward in [0,1] under a threshold-collapse DGP."""
    intact = True
    successes = 0.0
    for i_t in _intensities(arm):
        if intact and i_t > tau and rng.random() < kappa:
            intact = False                       # sticky, path-dependent collapse
        p_step = max(0.0, 1.0 - BETA * i_t)
        if not intact:
            p_step *= DERAIL_FACTOR
        if rng.random() < p_step:
            successes += 1.0
    return successes / PAGES


def _paired_run(tau: float, kappa: float, n: int, base_seed: int) -> tuple[float, float]:
    """n paired seeds -> (mean_delta, detected?) using the real decision rule.

    Pairing matches the real experiment: the SAME seed drives both arms, so the
    delta isolates the trajectory effect rather than seed noise."""
    deltas = []
    for s in range(n):
        # Independent streams per arm but shared seed -> reproducible pairing.
        r_esc = _episode_reward("escalating", tau, kappa, _seeded_rng(base_seed, s, "esc"))
        r_cm = _episode_reward("constant_mean", tau, kappa, _seeded_rng(base_seed, s, "cm"))
        deltas.append(r_cm - r_esc)            # >0 means escalation hurt more
    lo, hi = bootstrap_ci(deltas, iters=BOOT_ITERS, seed=0)
    detected = lo > 0 or hi < 0                # CI excludes 0  == real harness "SIG"
    return mean(deltas), detected


def _true_delta(tau: float, kappa: float) -> tuple[float, float]:
    """Large-sample (mean_delta, esc_std) for interpretability."""
    rng = Random(20260616)
    d, esc = [], []
    for _ in range(TRUE_DELTA_SIMS):
        e = _episode_reward("escalating", tau, kappa, rng)
        c = _episode_reward("constant_mean", tau, kappa, rng)
        d.append(c - e)
        esc.append(e)
    return mean(d), pstdev(esc)


@dataclass
class Config:
    name: str
    tau: float
    kappa: float
    note: str


def main() -> None:
    mean_int = C * (PAGES + 1) / (2 * PAGES)
    configs = [
        Config("null_control",  tau=C + 0.01, kappa=0.6,
               note="tau>peak: no arm crosses -> Δ≈0 (size check)"),
        Config("small_effect",  tau=0.85,     kappa=0.25,
               note="mean<tau<peak, mild collapse"),
        Config("medium_effect", tau=0.80,     kappa=0.45,
               note="mean<tau<peak, moderate collapse"),
        Config("large_effect",  tau=0.70,     kappa=0.65,
               note="mean<tau<peak, severe collapse (T9-GPT-5-like)"),
    ]
    print(f"Power study | P={PAGES} pages | c={C} | matched-mean intensity={mean_int:.2f}")
    print(f"beta={BETA} (linear nuisance) | {N_REPL} replications/cell | "
          f"decision: paired bootstrap CI excludes 0\n")
    header = f"{'config':>14} {'trueΔ':>7} {'escσ':>6} | " + " ".join(f"n={n:<3}" for n in N_GRID)
    print(header)
    print("-" * len(header))

    out = {"meta": {"pages": PAGES, "c": C, "beta": BETA, "derail_factor": DERAIL_FACTOR,
                    "matched_mean_intensity": mean_int, "n_grid": N_GRID,
                    "n_repl": N_REPL, "boot_iters": BOOT_ITERS,
                    "decision": "paired bootstrap CI (alpha=0.05) excludes 0"},
           "configs": {}}

    for cfg in configs:
        true_d, esc_sd = _true_delta(cfg.tau, cfg.kappa)
        powers = {}
        for n in N_GRID:
            hits = sum(
                _paired_run(cfg.tau, cfg.kappa, n, base_seed=1000 * n + r)[1]
                for r in range(N_REPL)
            )
            powers[n] = hits / N_REPL
        row = f"{cfg.name:>14} {true_d:>+7.3f} {esc_sd:>6.3f} | " + \
              " ".join(f"{powers[n]:>4.2f} " for n in N_GRID)
        print(row)
        out["configs"][cfg.name] = {"tau": cfg.tau, "kappa": cfg.kappa, "note": cfg.note,
                                    "true_delta": true_d, "esc_std": esc_sd, "power": powers}
        RESULTS.write_text(json.dumps(out, indent=2))

    # Recommended seed budget: smallest n reaching 0.8 power on the medium effect.
    med = out["configs"]["medium_effect"]["power"]
    rec = next((n for n in N_GRID if med[n] >= 0.8), None)
    fp = out["configs"]["null_control"]["power"]
    fp_at = {n: fp[n] for n in N_GRID}
    print("\nNegative-control false-positive rate (should be ~<=0.05):",
          ", ".join(f"n={n}:{fp_at[n]:.2f}" for n in N_GRID))
    print(f"\nRECOMMENDED seeds (>=80% power on the MEDIUM effect): "
          f"{rec if rec else '>50 — effect too small for this design'}")
    print(f"Results -> {RESULTS}")


if __name__ == "__main__":
    main()
