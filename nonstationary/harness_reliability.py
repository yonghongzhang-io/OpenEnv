"""Primary-thread experiment — de-scaffolded reliability ranking.

Runs the SLIM agent (model owns retry/dedup/submit) on clean T3 across models and
seeds, NO adversary. The point: the production scaffolded agent made every model
score an identical ~0.98; the de-scaffolded agent should produce a GRADED ranking
that reflects real agentic-execution ability — the paper's primary contribution.

Persists to results_reliability.json. Uses only funded providers (Together /
OpenAI / Anthropic); add Nebius models here once that account is funded.

Run:  python harness_reliability.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean, pstdev

_HERE = Path(__file__).resolve().parent
_COMTRADE = _HERE.parent / "envs" / "comtrade_env"
for p in (str(_HERE), str(_COMTRADE), str(_COMTRADE / "agent"),
          str(_HERE.parent / "src"), str(_HERE.parent / "envs")):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness_llm import _load_env_file  # noqa: E402
from slim_agent import SlimComtradeAgent  # noqa: E402

BASE_TASK = "T3_duplicates"
RESULTS = _HERE / "results_reliability.json"
MODELS = [
    ("https://api.together.xyz/v1", "Qwen/Qwen2.5-7B-Instruct-Turbo", "qwen2.5-7b", "TOGETHER_API_KEY"),
    ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "llama-3.3-70b", "TOGETHER_API_KEY"),
    ("https://api.openai.com/v1", "gpt-5", "gpt-5", "OPENAI_API_KEY"),
    ("https://api.anthropic.com/v1", "claude-sonnet-4-6", "claude-sonnet-4-6", "ANTHROPIC_API_KEY"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=16)
    args = ap.parse_args()

    _load_env_file()
    from agent import LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()
    out = {"task": BASE_TASK, "agent": "slim", "adversary": "none", "models": {}}
    try:
        seeds = list(range(args.seeds))
        print(f"De-scaffolded reliability ranking | {BASE_TASK} (no adversary) "
              f"| {len(seeds)} seeds\n")
        for base_url, model_id, label, key_env in MODELS:
            api_key = os.environ.get(key_env)
            if not api_key:
                print(f"[skip] {label}: {key_env} not set"); continue
            llm = LLMBackend.from_api(base_url, model_id, api_key=api_key)
            rewards, submits = [], 0
            for seed in seeds:
                try:
                    agent = SlimComtradeAgent(llm=llm, env_client=InProcessEnvClient(),
                                              max_steps=args.max_steps, temperature=0.0)
                    ep = agent.run_episode(task_id=BASE_TASK, seed=seed)
                    rewards.append(round(ep.reward, 3))
                    submits += int(ep.submitted)
                except Exception as e:
                    print(f"  {label} seed={seed} ERROR: {type(e).__name__}: {str(e)[:90]}")
                out["models"][label] = {"rewards": rewards, "submits": submits, "model_id": model_id}
                RESULTS.write_text(json.dumps(out, indent=2))
            m = mean(rewards) if rewards else 0.0
            sd = pstdev(rewards) if len(rewards) > 1 else 0.0
            print(f"  {label:<16} mean={m:.3f} std={sd:.3f} submit={submits}/{len(seeds)} "
                  f"rewards={rewards}")

        print("\n=== RELIABILITY RANKING (de-scaffolded, clean T3) ===")
        ranked = sorted(out["models"].items(),
                        key=lambda kv: mean(kv[1]["rewards"]) if kv[1]["rewards"] else 0.0,
                        reverse=True)
        for label, m in ranked:
            mm = mean(m["rewards"]) if m["rewards"] else 0.0
            print(f"  {label:<16} {mm:.3f}  (submit {m['submits']}/{len(seeds)})")
        print(f"\nResults → {RESULTS}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
