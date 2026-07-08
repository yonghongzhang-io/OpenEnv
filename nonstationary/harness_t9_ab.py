"""PILOT: escalating vs matched-mean-constant A/B with a real (cheap) LLM.

Goal of THIS pilot (per the power study, n=10 on one cheap model):
  1. validate the A/B harness end-to-end against a real API,
  2. read the SIGNAL DIRECTION (is escalation worse, Δ>0?),
  3. measure per-seed wall-clock + rough cost,
before committing frontier-API money at the recommended n≈20-30.

DESIGN NOTE — why T3 base, not T9 base:
  T9's task carries a built-in `mode:adaptive` escalation at the mock level that
  cannot be turned off or made "constant" via the client interface, so wrapping
  it would DOUBLE-stack escalation and break the matched-mean control. Instead we
  put the FULL T9 *mechanism* in the configurable wrapper (escalating 429 +
  duplicates + totals + a threshold budget-squeeze) and run it over a small,
  clean base (T3, 25 rows) whose own mild faults are an IDENTICAL backdrop in
  both arms. The two arms therefore differ ONLY in trajectory:

    escalating    : intensity ramps 0 -> c (LinearSchedule).
    constant_mean : intensity held at the escalating arm's average c*(P+1)/(2P).

  Both have the SAME average intensity. They differ only in whether the path
  CROSSES the squeeze/totals thresholds (0.75): the constant arm sits at the
  mean (~0.6 < 0.75) and never trips them; the escalating arm crosses them late.
  That order-dependence is exactly the "trajectory hurts beyond matched average"
  effect Claim B predicts. A fully T9-data-faithful run needs a 1-line `T9_clean`
  task (mode:none, same query/size); that is the next step if the pilot shows
  promise.

Run (background recommended):
  PYTHONPATH=../src:../envs:. python harness_t9_ab.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_COMTRADE = _HERE.parent / "envs" / "comtrade_env"
for p in (str(_HERE), str(_COMTRADE), str(_COMTRADE / "agent"),
          str(_HERE.parent / "src"), str(_HERE.parent / "envs")):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness_llm import AdversarialEnvClient, _load_env_file       # noqa: E402
from harness_llm_headline import paired_summary                     # noqa: E402
from adapters import ComtradeAdapter                                # noqa: E402
from core import AdversarialWrapper, EscalatingAdversary, LinearSchedule, StepSchedule  # noqa: E402
from slim_agent import SlimComtradeAgent                            # noqa: E402

BASE_TASK = "T3_duplicates"          # small (25 rows) clean-ish base
C = 1.0                              # peak intensity of the escalating arm
SEEDS = int(os.environ.get("AB_SEEDS", "10"))
MAX_STEPS = 18
MAX_TOKENS = 5000
SQUEEZE_AT = 0.75                    # threshold for budget-squeeze + totals
SQUEEZE = 4                          # requests removed when the squeeze fires
BUDGET = 14                          # tight enough that a late squeeze bites
RESULTS = _HERE / "results_t9_ab_pilot.json"

# Cheap pilot: Llama-3.3-70B only (it submits, and it is the model that was
# bimodal on T9 — the most likely place to see B).
MODELS = [
    ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo",
     "llama-3.3-70b", "TOGETHER_API_KEY"),
]


def _make_adversary(kind: str, pages: int, seed: int) -> EscalatingAdversary:
    """T9 mechanism via the wrapper. Both arms share every parameter EXCEPT the
    schedule (escalating ramp vs constant at the ramp's mean), so the only
    difference is trajectory."""
    if kind == "escalating":
        sched = LinearSchedule(per_success=C / pages, cap=C)
    elif kind == "constant_mean":
        sched = StepSchedule({0: C * (pages + 1) / (2 * pages)})
    else:
        raise ValueError(kind)
    return EscalatingAdversary(
        sched, seed=seed,
        fault_scale=0.3, fault_status=429,           # escalating 429s -> retry decisions
        corrupt_kind="duplicate", corrupt_scale=0.4,  # escalating duplicates -> dedup
        budget_squeeze_at=(SQUEEZE_AT,), budget_squeeze=SQUEEZE,  # order-dependent squeeze
        latency_scale=0.0,
    )


def run_one(llm, InProcessEnvClient, kind: str, pages: int, seed: int):
    inner = InProcessEnvClient()
    wrapper = AdversarialWrapper(
        _make_adversary(kind, pages, seed),
        ComtradeAdapter(totals_at=SQUEEZE_AT),
        seed=seed, budget_total=BUDGET,
    )
    client = AdversarialEnvClient(inner, wrapper)
    agent = SlimComtradeAgent(llm=llm, env_client=client, max_steps=MAX_STEPS,
                              temperature=0.0, max_tokens=MAX_TOKENS)
    t0 = time.monotonic()
    ep = agent.run_episode(task_id=BASE_TASK, seed=seed)
    return float(ep.reward), bool(ep.submitted), time.monotonic() - t0


def main() -> None:
    _load_env_file()
    from agent import LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()
    mean_int = C * 1.0  # placeholder; recomputed with pages below
    out = {"task": f"{BASE_TASK}+T9mechanism", "c": C, "regime": "observable+squeeze",
           "agent": "slim", "seeds": SEEDS, "budget": BUDGET,
           "squeeze_at": SQUEEZE_AT, "squeeze": SQUEEZE, "models": {}}
    try:
        task = env._tasks_mod.get_task(BASE_TASK)
        pages = max(1, math.ceil(int(task.constraints["total_rows"]) / 10))
        mean_int = C * (pages + 1) / (2 * pages)
        print(f"PILOT T9-mechanism A/B | base={BASE_TASK} ({pages} pages) | c={C} "
              f"(const@mean={mean_int:.2f}) | {SEEDS} seeds/arm | budget={BUDGET}\n"
              f"escalating crosses squeeze@{SQUEEZE_AT}; constant@mean={mean_int:.2f} does not.\n")
        t_start = time.monotonic()
        for base_url, model_id, label, key_env in MODELS:
            api_key = os.environ.get(key_env)
            if not api_key:
                print(f"[skip] {label}: {key_env} not set"); continue
            print(f"--- {label} ---", flush=True)
            llm = LLMBackend.from_api(base_url, model_id, api_key=api_key)
            esc, cm, n_submit, durs = {}, {}, 0, []
            for kind, bucket in (("escalating", esc), ("constant_mean", cm)):
                for seed in range(SEEDS):
                    try:
                        r, submitted, dt = run_one(llm, InProcessEnvClient, kind, pages, seed)
                        bucket[seed] = r
                        n_submit += int(submitted)
                        durs.append(dt)
                        print(f"    {kind:13s} seed={seed:2d}  reward={r:.3f}  "
                              f"submit={submitted}  {dt:.1f}s", flush=True)
                    except Exception as e:
                        print(f"    {kind} seed={seed} ERROR: {type(e).__name__}: {str(e)[:120]}",
                              flush=True)
                        continue
                    out["models"][label] = {"escalating": esc, "constant_mean": cm,
                                            "n_submit": n_submit, "model_id": model_id,
                                            "mean_secs_per_episode": round(sum(durs) / len(durs), 2)}
                    RESULTS.write_text(json.dumps(out, indent=2))
            if esc and cm and (set(esc) & set(cm)):
                s = paired_summary(esc, cm)
                out["models"][label]["summary"] = s
                RESULTS.write_text(json.dumps(out, indent=2))
                sig = "SIG" if (s["ci"][0] > 0 or s["ci"][1] < 0) else "n.s."
                direction = ("escalating WORSE" if s["mean_delta"] > 0
                             else "escalating BETTER/equal")
                print(f"\n  esc={s['esc_mean']:.3f}  const@mean={s['cm_mean']:.3f}  "
                      f"Δ={s['mean_delta']:+.3f}  CI=[{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]  "
                      f"pos={s['n_pos']}/{s['n']}  p={s['p_value']:.3f}  {sig}  ({direction})")
                print(f"  submit {n_submit}/{2*SEEDS} | "
                      f"~{out['models'][label]['mean_secs_per_episode']:.1f}s/episode\n")
        print(f"Total wall-clock: {(time.monotonic() - t_start)/60:.1f} min")
        print(f"Results -> {RESULTS}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
