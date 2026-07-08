"""Phase 3 headline run — multi-model, multi-seed non-stationarity penalty with stats.

For each model: paired arms (same seeds) escalating(0→c) vs constant@mean on the
real comtrade_env under the OBSERVABLE regime (escalating 429 + duplicates).
Paired analysis per model:
  Δ_seed = reward(constant@mean, seed) − reward(escalating, seed)
  report mean Δ, bootstrap CI of mean Δ, #seeds with Δ>0, and a sign-flip
  permutation p-value (two-sided). CI excluding 0 ⇒ significant trajectory effect.

Results are persisted incrementally to results_headline.json so a slow/failing
model (e.g. GPT-5 reasoning) never loses the cheaper models' data.

Run:  python harness_llm_headline.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from statistics import mean

_HERE = Path(__file__).resolve().parent
_COMTRADE = _HERE.parent / "envs" / "comtrade_env"
for p in (str(_HERE), str(_COMTRADE), str(_COMTRADE / "agent"),
          str(_HERE.parent / "src"), str(_HERE.parent / "envs")):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness_llm import AdversarialEnvClient, BASE_TASK, _load_env_file  # noqa: E402
from harness_nonstationary import make_adversary  # noqa: E402
from adapters import ComtradeAdapter  # noqa: E402
from core import AdversarialWrapper  # noqa: E402
from metrics import bootstrap_ci  # noqa: E402

C = 1.0
REGIME = "observable"
RESULTS_PATH = _HERE / "results_headline.json"

# (provider_base_url, model_id, label, key_env, n_seeds, max_steps)
MODELS = [
    ("https://api.together.xyz/v1", "Qwen/Qwen2.5-7B-Instruct-Turbo", "qwen2.5-7b", "TOGETHER_API_KEY", 10, 16),
    ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "llama-3.3-70b", "TOGETHER_API_KEY", 10, 16),
    ("https://api.openai.com/v1", "gpt-5", "gpt-5", "OPENAI_API_KEY", 3, 12),
]


def sign_flip_p(deltas, iters=10000, seed=0):
    """Two-sided paired permutation (sign-flip) p-value."""
    rng = random.Random(seed)
    obs = abs(mean(deltas))
    hits = sum(
        1 for _ in range(iters)
        if abs(mean(d if rng.random() < 0.5 else -d for d in deltas)) >= obs - 1e-12
    )
    return hits / iters


def paired_summary(esc: dict, cm: dict) -> dict:
    common = sorted(set(esc) & set(cm))
    deltas = [cm[s] - esc[s] for s in common]
    lo, hi = bootstrap_ci(deltas, seed=0)
    return {
        "n": len(common),
        "esc_mean": mean(esc[s] for s in common),
        "cm_mean": mean(cm[s] for s in common),
        "mean_delta": mean(deltas),
        "ci": [lo, hi],
        "n_pos": sum(1 for d in deltas if d > 0),
        "p_value": sign_flip_p(deltas),
        "deltas": deltas,
    }


def main() -> None:
    _load_env_file()
    from agent import ComtradeAgent, LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()  # start mock once
    all_results = {"task": BASE_TASK, "c": C, "regime": REGIME, "models": {}}
    try:
        task = env._tasks_mod.get_task(BASE_TASK)
        pages = max(1, math.ceil(
            int(task.constraints["total_rows"]) / int(task.constraints["page_size"])))
        mean_level = C * (pages + 1) / (2 * pages)
        print(f"Headline run | base={BASE_TASK} ({pages} pages) | regime={REGIME} "
              f"| c={C} (constant@mean={mean_level:.2f})\n")

        for base_url, model_id, label, key_env, n_seeds, max_steps in MODELS:
            api_key = os.environ.get(key_env)
            if not api_key:
                print(f"[skip] {label}: {key_env} not set")
                continue
            print(f"--- {label}  ({n_seeds} seeds/arm) ---")
            llm = LLMBackend.from_api(base_url, model_id, api_key=api_key)
            esc, cm, errors = {}, {}, 0
            for kind, bucket in (("escalating", esc), ("constant_mean", cm)):
                for seed in range(n_seeds):
                    try:
                        inner = InProcessEnvClient()
                        wrapper = AdversarialWrapper(
                            make_adversary(kind, C, pages, seed, regime=REGIME),
                            ComtradeAdapter(totals_at=2.0), seed=seed, budget_total=50)
                        client = AdversarialEnvClient(inner, wrapper)
                        agent = ComtradeAgent(llm=llm, env_client=client,
                                              max_steps=max_steps, temperature=0.0)
                        r = float(agent.run_episode(task_id=BASE_TASK, seed=seed).reward)
                        bucket[seed] = r
                    except Exception as e:
                        errors += 1
                        print(f"    {kind} seed={seed} ERROR: {type(e).__name__}: {str(e)[:120]}")
                        continue
                    # incremental persistence
                    all_results["models"][label] = {"escalating": esc, "constant_mean": cm,
                                                     "errors": errors, "model_id": model_id}
                    RESULTS_PATH.write_text(json.dumps(all_results, indent=2))
            if esc and cm and (set(esc) & set(cm)):
                s = paired_summary(esc, cm)
                all_results["models"][label]["summary"] = s
                RESULTS_PATH.write_text(json.dumps(all_results, indent=2))
                sig = "SIGNIFICANT" if (s["ci"][0] > 0 or s["ci"][1] < 0) else "n.s."
                print(f"  esc mean={s['esc_mean']:.3f}  const@mean mean={s['cm_mean']:.3f}")
                print(f"  Δ={s['mean_delta']:+.3f}  95%CI=[{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]  "
                      f"pos={s['n_pos']}/{s['n']}  p={s['p_value']:.3f}  → {sig}\n")
            else:
                print(f"  no paired data for {label} (errors={errors})\n")

        print("=== SUMMARY (Δ>0 ⇒ escalation hurts beyond matched avg difficulty) ===")
        print(f"{'model':>16} {'n':>3} {'esc':>6} {'const':>6} {'Δ':>7} {'95% CI':>17} {'p':>6}")
        for label, m in all_results["models"].items():
            s = m.get("summary")
            if not s:
                print(f"{label:>16}  (incomplete, errors={m.get('errors', 0)})")
                continue
            print(f"{label:>16} {s['n']:>3} {s['esc_mean']:>6.3f} {s['cm_mean']:>6.3f} "
                  f"{s['mean_delta']:>+7.3f} [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] {s['p_value']:>6.3f}")
        print(f"\nResults persisted to {RESULTS_PATH}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
