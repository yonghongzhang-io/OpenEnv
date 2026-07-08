"""Paper experiments E1 + E2 — the AAAI-27 headline harness.

E1 (degradation curves — the guaranteed figure):
    For each model, hold adversary intensity CONSTANT at level L in
    {0, 0.25, 0.5, 0.75, 1.0} and run N seeded episodes per level on a clean
    base task (T9_clean, 5 pages). Level 0 is the static benchmark point.
    Output per model: mean / std / worst / CVaR / Reliability@tau vs level,
    plus degradation_score and reliability_gap (metrics.py). The paper claim:
    models that tie at level 0 diverge in WHERE and HOW HARD they collapse.

E2 (matched-mean escalation A/B — the trajectory effect):
    escalating(0->c, LinearSchedule driven by successes)   vs
    constant@mean(= c*(P+1)/(2P), StepSchedule)
    Same average intensity; only the ESCALATING arm crosses the squeeze/totals
    threshold (0.75 > mean 0.6), which (post-fix) actually bites: the wrapper
    budget is enforced at fetch time, every fetch (clean or 429) bills quota,
    and a fired squeeze shrinks the remaining budget mid-episode. Delta > 0
    means the trajectory hurts beyond matched average difficulty.

Design lessons from the pilots baked in here:
  - SlimComtradeAgent only (the production agent's scaffolding auto-dedups and
    auto-submits, erasing model differences — Qwen == Llama byte-for-byte).
  - T9_clean base (75 rows, 5 pages): escalation crosses thresholds at success
    4 of 5, leaving a full page + retries exposed to the squeeze. T3 (3 pages)
    crossed only on the last success, so the squeeze had nothing left to bite.
  - Focus models with headroom (claude ~0.94, gpt-5 ~0.81 clean on slim);
    llama sits at a ~0.5 floor dominated by its own execution failures.
  - Power study (results_power.json): large effects need n=8-12, medium 30-50.

Run:
  python harness_paper.py e1 --models claude,gpt5,llama,qwen --seeds 10
  python harness_paper.py e2 --models claude,gpt5 --seeds 20
  python harness_paper.py e1 --models llama --seeds 2 --levels 0,1.0   # smoke
Results persist incrementally to results_paper_{e1,e2}.json and runs RESUME:
already-recorded (model, level/arm, seed) cells are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from random import Random
from statistics import mean, pstdev

_HERE = Path(__file__).resolve().parent
_COMTRADE = _HERE.parent / "envs" / "comtrade_env"
for p in (str(_HERE), str(_COMTRADE), str(_COMTRADE / "agent"),
          str(_HERE.parent / "src"), str(_HERE.parent / "envs")):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness_llm import AdversarialEnvClient, _load_env_file            # noqa: E402
from adapters import ComtradeAdapter                                    # noqa: E402
from core import AdversarialWrapper, EscalatingAdversary, LinearSchedule, StepSchedule  # noqa: E402
from metrics import bootstrap_ci, cvar                                   # noqa: E402
from slim_agent import SlimComtradeAgent                                 # noqa: E402

TASK = "T9_clean"            # 75 rows / 15 per page = 5 pages, no built-in faults
FAULT_SCALE = 0.3            # P(429) at intensity 1
CORRUPT_SCALE = 0.4          # duplicate rate at intensity 1
TAU = 0.9                    # Reliability@tau threshold

# label -> (base_url, model_id, key_env, reasoning?)
MODEL_REGISTRY = {
    "claude": ("https://api.anthropic.com/v1", "claude-sonnet-4-6", "ANTHROPIC_API_KEY", False),
    "gpt5": ("https://api.openai.com/v1", "gpt-5", "OPENAI_API_KEY", True),
    "llama": ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo",
              "TOGETHER_API_KEY", False),
    "qwen": ("https://api.together.xyz/v1", "Qwen/Qwen2.5-7B-Instruct-Turbo",
             "TOGETHER_API_KEY", False),
    "kimi": ("https://api.moonshot.cn/v1", "moonshot-v1-128k", "KIMI_API_KEY", False),
}


def sign_flip_p(deltas, iters=10000, seed=0):
    """Two-sided paired permutation (sign-flip) p-value."""
    rng = Random(seed)
    obs = abs(mean(deltas))
    hits = sum(
        1 for _ in range(iters)
        if abs(mean(d if rng.random() < 0.5 else -d for d in deltas)) >= obs - 1e-12
    )
    return hits / iters


def arm_stats(rewards: list) -> dict:
    lo, hi = bootstrap_ci(rewards, seed=0)
    return {
        "n": len(rewards),
        "mean": mean(rewards) if rewards else 0.0,
        "std": pstdev(rewards) if len(rewards) > 1 else 0.0,
        "worst": min(rewards) if rewards else 0.0,
        "cvar": cvar(rewards, 0.2),
        "rel_at_tau": sum(1 for r in rewards if r >= TAU) / len(rewards) if rewards else 0.0,
        "ci": [lo, hi],
    }


def make_schedule(kind: str, c: float, pages: int, level: float | None = None):
    if kind == "constant":
        return StepSchedule({0: level})
    if kind == "escalating":
        return LinearSchedule(per_success=c / pages, cap=c)
    if kind == "constant_mean":
        return StepSchedule({0: c * (pages + 1) / (2 * pages)})
    raise ValueError(kind)


def run_episode(llm, InProcessEnvClient, schedule, seed: int, *,
                budget: int, squeeze_at: tuple, squeeze: int,
                totals_at: float, max_steps: int, max_tokens: int):
    adversary = EscalatingAdversary(
        schedule, seed=seed,
        fault_scale=FAULT_SCALE, fault_status=429,
        corrupt_kind="duplicate", corrupt_scale=CORRUPT_SCALE,
        budget_squeeze_at=squeeze_at, budget_squeeze=squeeze,
        latency_scale=0.0,
    )
    wrapper = AdversarialWrapper(adversary, ComtradeAdapter(totals_at=totals_at),
                                 seed=seed, budget_total=budget)
    client = AdversarialEnvClient(InProcessEnvClient(), wrapper)
    agent = SlimComtradeAgent(llm=llm, env_client=client, max_steps=max_steps,
                              temperature=0.0, max_tokens=max_tokens)
    t0 = time.monotonic()
    ep = agent.run_episode(task_id=TASK, seed=seed)
    return {"reward": float(ep.reward), "submitted": bool(ep.submitted),
            "secs": round(time.monotonic() - t0, 1)}


def load_results(path: Path, header: dict) -> dict:
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if data.get("exp") == header.get("exp"):
                print(f"[resume] loaded {path.name}; completed cells are skipped")
                data.update({k: v for k, v in header.items() if k != "models"})
                data.setdefault("models", {})
                return data
        except json.JSONDecodeError:
            print(f"[warn] {path.name} unreadable, starting fresh")
    header["models"] = {}
    return header


def setup(models_arg: str):
    _load_env_file()
    from agent import LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()  # starts the shared mock service once
    task = env._tasks_mod.get_task(TASK)
    pages = max(1, math.ceil(int(task.constraints["total_rows"])
                             / int(task.constraints["page_size"])))
    models = []
    for label in [m.strip() for m in models_arg.split(",") if m.strip()]:
        if label not in MODEL_REGISTRY:
            sys.exit(f"unknown model '{label}'; choose from {sorted(MODEL_REGISTRY)}")
        base_url, model_id, key_env, reasoning = MODEL_REGISTRY[label]
        api_key = os.environ.get(key_env)
        if not api_key:
            print(f"[skip] {label}: {key_env} not set")
            continue
        llm = LLMBackend.from_api(base_url, model_id, api_key=api_key)
        models.append((label, model_id, llm, 9000 if reasoning else 6000))
    if not models:
        sys.exit("no usable models (missing API keys?)")
    return env, InProcessEnvClient, pages, models


def cmd_e1(args) -> None:
    levels = [float(x) for x in args.levels.split(",")]
    path = _HERE / "results_paper_e1.json"
    env, InProcessEnvClient, pages, models = setup(args.models)
    out = load_results(path, {
        "exp": "e1", "task": TASK, "pages": pages, "levels": levels,
        "seeds": args.seeds, "budget": args.budget, "tau": TAU,
        "fault_scale": FAULT_SCALE, "corrupt_scale": CORRUPT_SCALE,
    })
    try:
        print(f"E1 degradation curves | {TASK} ({pages} pages) | levels={levels} "
              f"| {args.seeds} seeds/level | budget={args.budget}\n")
        for label, model_id, llm, max_tokens in models:
            m = out["models"].setdefault(label, {"model_id": model_id, "levels": {}, "errors": 0})
            print(f"--- {label} ---", flush=True)
            for level in levels:
                cell = m["levels"].setdefault(f"{level:g}", {})
                for seed in range(args.seeds):
                    if str(seed) in cell:
                        continue
                    try:
                        r = run_episode(
                            llm, InProcessEnvClient,
                            make_schedule("constant", 1.0, pages, level=level), seed,
                            budget=args.budget, squeeze_at=(), squeeze=0,
                            totals_at=args.totals_at, max_steps=args.max_steps,
                            max_tokens=max_tokens)
                        cell[str(seed)] = r
                        print(f"    L={level:<5g} seed={seed:2d} reward={r['reward']:.3f} "
                              f"submit={r['submitted']} {r['secs']}s", flush=True)
                    except Exception as e:
                        m["errors"] += 1
                        print(f"    L={level:g} seed={seed} ERROR: "
                              f"{type(e).__name__}: {str(e)[:120]}", flush=True)
                        continue
                    path.write_text(json.dumps(out, indent=2))
            # per-model summary across levels
            summary = {}
            for lv, cell in sorted(m["levels"].items(), key=lambda kv: float(kv[0])):
                rewards = [c["reward"] for c in cell.values()]
                if rewards:
                    summary[lv] = arm_stats(rewards)
            if summary:
                lvls = sorted(summary, key=float)
                summary["degradation_score"] = summary[lvls[0]]["mean"] - summary[lvls[-1]]["mean"]
                summary["reliability_gap"] = summary[lvls[0]]["mean"] - summary[lvls[-1]]["worst"]
                m["summary"] = summary
                path.write_text(json.dumps(out, indent=2))
                print(f"  {'level':>6} {'mean':>6} {'std':>6} {'worst':>6} "
                      f"{'CVaR':>6} {f'rel@{TAU}':>8}")
                for lv in lvls:
                    s = summary[lv]
                    print(f"  {lv:>6} {s['mean']:>6.3f} {s['std']:>6.3f} "
                          f"{s['worst']:>6.3f} {s['cvar']:>6.3f} {s['rel_at_tau']:>8.2f}")
                print(f"  degradation={summary['degradation_score']:+.3f}  "
                      f"reliability_gap={summary['reliability_gap']:+.3f}\n")
        print(f"Results -> {path}")
    finally:
        env.close()


def cmd_e2(args) -> None:
    path = _HERE / "results_paper_e2.json"
    env, InProcessEnvClient, pages, models = setup(args.models)
    mean_int = args.c * (pages + 1) / (2 * pages)
    if not (mean_int < args.squeeze_at <= args.c):
        sys.exit(f"need mean ({mean_int:.2f}) < squeeze_at ({args.squeeze_at}) <= c ({args.c}) "
                 "so ONLY the escalating arm crosses the threshold")
    out = load_results(path, {
        "exp": "e2", "task": TASK, "pages": pages, "c": args.c,
        "mean_intensity": round(mean_int, 3), "seeds": args.seeds,
        "budget": args.budget, "squeeze_at": args.squeeze_at, "squeeze": args.squeeze,
        "fault_scale": FAULT_SCALE, "corrupt_scale": CORRUPT_SCALE, "tau": TAU,
    })
    try:
        print(f"E2 matched-mean A/B | {TASK} ({pages} pages) | c={args.c} "
              f"(const@mean={mean_int:.2f}) | squeeze -{args.squeeze}@{args.squeeze_at} "
              f"| budget={args.budget} | {args.seeds} seeds/arm\n"
              f"Only the escalating arm crosses {args.squeeze_at}; the squeeze is ENFORCED.\n")
        for label, model_id, llm, max_tokens in models:
            m = out["models"].setdefault(
                label, {"model_id": model_id, "escalating": {}, "constant_mean": {}, "errors": 0})
            print(f"--- {label} ---", flush=True)
            for kind in ("escalating", "constant_mean"):
                cell = m[kind]
                for seed in range(args.seeds):
                    if str(seed) in cell:
                        continue
                    try:
                        r = run_episode(
                            llm, InProcessEnvClient,
                            make_schedule(kind, args.c, pages), seed,
                            budget=args.budget, squeeze_at=(args.squeeze_at,),
                            squeeze=args.squeeze, totals_at=args.squeeze_at,
                            max_steps=args.max_steps, max_tokens=max_tokens)
                        cell[str(seed)] = r
                        print(f"    {kind:13s} seed={seed:2d} reward={r['reward']:.3f} "
                              f"submit={r['submitted']} {r['secs']}s", flush=True)
                    except Exception as e:
                        m["errors"] += 1
                        print(f"    {kind} seed={seed} ERROR: "
                              f"{type(e).__name__}: {str(e)[:120]}", flush=True)
                        continue
                    path.write_text(json.dumps(out, indent=2))
            esc = {s: c["reward"] for s, c in m["escalating"].items()}
            cm = {s: c["reward"] for s, c in m["constant_mean"].items()}
            common = sorted(set(esc) & set(cm), key=int)
            if common:
                deltas = [cm[s] - esc[s] for s in common]
                lo, hi = bootstrap_ci(deltas, seed=0)
                m["summary"] = {
                    "n": len(common),
                    "escalating": arm_stats([esc[s] for s in common]),
                    "constant_mean": arm_stats([cm[s] for s in common]),
                    "mean_delta": mean(deltas), "ci": [lo, hi],
                    "n_pos": sum(1 for d in deltas if d > 0),
                    "p_value": sign_flip_p(deltas), "deltas": deltas,
                }
                path.write_text(json.dumps(out, indent=2))
                s = m["summary"]
                sig = "SIGNIFICANT" if (lo > 0 or hi < 0) else "n.s."
                print(f"\n  esc:  mean={s['escalating']['mean']:.3f} "
                      f"worst={s['escalating']['worst']:.3f} cvar={s['escalating']['cvar']:.3f}")
                print(f"  cm:   mean={s['constant_mean']['mean']:.3f} "
                      f"worst={s['constant_mean']['worst']:.3f} cvar={s['constant_mean']['cvar']:.3f}")
                print(f"  Δ={s['mean_delta']:+.3f} 95%CI=[{lo:+.3f},{hi:+.3f}] "
                      f"pos={s['n_pos']}/{s['n']} p={s['p_value']:.3f} -> {sig}\n")
        print(f"Results -> {path}")
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e1 = sub.add_parser("e1", help="degradation curves at constant intensity levels")
    e1.add_argument("--models", default="claude,gpt5,llama,qwen")
    e1.add_argument("--seeds", type=int, default=10)
    e1.add_argument("--levels", default="0,0.25,0.5,0.75,1.0")
    e1.add_argument("--budget", type=int, default=12)
    e1.add_argument("--totals-at", type=float, default=0.75)
    e1.add_argument("--max-steps", type=int, default=16)
    e1.set_defaults(func=cmd_e1)

    e2 = sub.add_parser("e2", help="matched-mean escalating vs constant A/B")
    e2.add_argument("--models", default="claude,gpt5")
    e2.add_argument("--seeds", type=int, default=20)
    e2.add_argument("--c", type=float, default=1.0)
    e2.add_argument("--budget", type=int, default=9)
    e2.add_argument("--squeeze-at", type=float, default=0.75)
    e2.add_argument("--squeeze", type=int, default=3)
    e2.add_argument("--max-steps", type=int, default=16)
    e2.set_defaults(func=cmd_e2)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
