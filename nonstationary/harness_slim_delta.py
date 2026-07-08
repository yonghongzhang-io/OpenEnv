"""Phase 3 headline, take 2 — non-stationarity Δ with the VALID (slim) instrument.

Now that the slim agent makes the reward model-dependent, re-run the matched-mean
non-stationarity experiment (escalating(0→c) vs constant@mean) under the
OBSERVABLE adversary (escalating 429 + duplicates), on the small task T3 so the
LLM does the cleaning/retry/submit itself. Only models that COMPLETE the task
yield a usable Δ (a model that floors at 0 gives Δ=0 on both arms).

Paired per model: Δ=reward(constant@mean)−reward(escalating), bootstrap CI,
sign-flip p. Persists incrementally to results_slim_delta.json.

Run:  python harness_slim_delta.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from statistics import mean

_HERE = Path(__file__).resolve().parent
_COMTRADE = _HERE.parent / "envs" / "comtrade_env"
for p in (str(_HERE), str(_COMTRADE), str(_COMTRADE / "agent"),
          str(_HERE.parent / "src"), str(_HERE.parent / "envs")):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness_llm import AdversarialEnvClient, _load_env_file  # noqa: E402
from harness_llm_headline import paired_summary  # noqa: E402
from harness_nonstationary import make_adversary  # noqa: E402
from adapters import ComtradeAdapter  # noqa: E402
from core import AdversarialWrapper  # noqa: E402
from slim_agent import SlimComtradeAgent  # noqa: E402

BASE_TASK = "T3_duplicates"      # small (25 rows) so the LLM can clean it itself
C = 1.0
REGIME = "observable"
SEEDS = 3
MAX_STEPS = 18
RESULTS = _HERE / "results_slim_delta.json"

# Reasoning frontier (GPT-5, Claude) = where the T9 effect should live, if any;
# Llama-70B = non-reasoning control. Qwen-7B floors at 0 → excluded.
MODELS = [
    ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "llama-3.3-70b", "TOGETHER_API_KEY"),
    ("https://api.openai.com/v1", "gpt-5", "gpt-5", "OPENAI_API_KEY"),
    ("https://api.anthropic.com/v1", "claude-sonnet-4-6", "claude-sonnet-4-6", "ANTHROPIC_API_KEY"),
]


def run_one(llm, ComtradeAgent_unused, InProcessEnvClient, kind, pages, seed):
    inner = InProcessEnvClient()
    wrapper = AdversarialWrapper(
        make_adversary(kind, C, pages, seed, regime=REGIME),
        ComtradeAdapter(totals_at=2.0), seed=seed, budget_total=50)
    client = AdversarialEnvClient(inner, wrapper)
    agent = SlimComtradeAgent(llm=llm, env_client=client, max_steps=MAX_STEPS, temperature=0.0)
    ep = agent.run_episode(task_id=BASE_TASK, seed=seed)
    return float(ep.reward), bool(ep.submitted)


def main() -> None:
    _load_env_file()
    from agent import LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()
    out = {"task": BASE_TASK, "c": C, "regime": REGIME, "agent": "slim", "models": {}}
    try:
        task = env._tasks_mod.get_task(BASE_TASK)
        pages = max(1, math.ceil(int(task.constraints["total_rows"]) / int(task.constraints["page_size"])))
        print(f"Slim-agent Δ | {BASE_TASK} ({pages} pages) | regime={REGIME} | c={C} "
              f"(const@mean={C*(pages+1)/(2*pages):.2f}) | {SEEDS} seeds/arm\n")
        for base_url, model_id, label, key_env in MODELS:
            api_key = os.environ.get(key_env)
            if not api_key:
                print(f"[skip] {label}: {key_env} not set"); continue
            print(f"--- {label} ---")
            llm = LLMBackend.from_api(base_url, model_id, api_key=api_key)
            esc, cm, n_submit = {}, {}, 0
            for kind, bucket in (("escalating", esc), ("constant_mean", cm)):
                for seed in range(SEEDS):
                    try:
                        r, submitted = run_one(llm, None, InProcessEnvClient, kind, pages, seed)
                        bucket[seed] = r
                        n_submit += int(submitted)
                    except Exception as e:
                        print(f"    {kind} seed={seed} ERROR: {type(e).__name__}: {str(e)[:100]}")
                        continue
                    out["models"][label] = {"escalating": esc, "constant_mean": cm,
                                            "n_submit": n_submit, "model_id": model_id}
                    RESULTS.write_text(json.dumps(out, indent=2))
            if esc and cm and (set(esc) & set(cm)):
                s = paired_summary(esc, cm)
                out["models"][label]["summary"] = s
                RESULTS.write_text(json.dumps(out, indent=2))
                sig = "SIG" if (s["ci"][0] > 0 or s["ci"][1] < 0) else "n.s."
                print(f"  esc={s['esc_mean']:.3f}  const@mean={s['cm_mean']:.3f}  "
                      f"Δ={s['mean_delta']:+.3f}  CI=[{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]  "
                      f"pos={s['n_pos']}/{s['n']}  p={s['p_value']:.3f} {sig}  "
                      f"(submit {n_submit}/{2*SEEDS})\n")
            else:
                print(f"  no paired data (submit {n_submit}/{2*SEEDS})\n")
        print(f"Results → {RESULTS}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
