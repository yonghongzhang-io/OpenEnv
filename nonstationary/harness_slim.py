"""Validation: does the SLIM agent make the reward model-dependent?

Runs SlimComtradeAgent on T3_duplicates (≈25 rows, requires the model to dedup +
drop totals itself) for two different models, NO adversary, paired seeds. If the
production agent's model-blindness is fixed, per-seed rewards should now DIFFER
between Qwen and Llama (the whole point). If they're still identical, the
scaffolding wasn't the (only) cause.

Run:  python harness_slim.py --seeds 4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_COMTRADE = _HERE.parent / "envs" / "comtrade_env"
for p in (str(_HERE), str(_COMTRADE), str(_COMTRADE / "agent"),
          str(_HERE.parent / "src"), str(_HERE.parent / "envs")):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness_llm import _load_env_file  # noqa: E402
from slim_agent import SlimComtradeAgent  # noqa: E402

BASE_TASK = "T3_duplicates"
MODELS = [
    ("https://api.together.xyz/v1", "Qwen/Qwen2.5-7B-Instruct-Turbo", "qwen2.5-7b", "TOGETHER_API_KEY"),
    ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "llama-3.3-70b", "TOGETHER_API_KEY"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=14)
    args = ap.parse_args()

    _load_env_file()
    from agent import LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()
    try:
        seeds = list(range(args.seeds))
        print(f"Slim-agent model-dependence check on {BASE_TASK} (no adversary), "
              f"{len(seeds)} seeds.\n")
        per_model = {}
        for base_url, model_id, label, key_env in MODELS:
            api_key = os.environ.get(key_env)
            if not api_key:
                print(f"[skip] {label}: {key_env} not set")
                continue
            llm = LLMBackend.from_api(base_url, model_id, api_key=api_key)
            rewards = []
            for seed in seeds:
                client = InProcessEnvClient()
                agent = SlimComtradeAgent(llm=llm, env_client=client,
                                          max_steps=args.max_steps, temperature=0.0)
                ep = agent.run_episode(task_id=BASE_TASK, seed=seed)
                rewards.append(round(ep.reward, 3))
                flag = "" if ep.submitted else f"  (no submit: {ep.error})"
                print(f"  {label:<14} seed={seed}  reward={ep.reward:.3f}  "
                      f"score={ep.score:.1f}  steps={ep.steps}{flag}")
            per_model[label] = rewards
            print()

        labels = list(per_model)
        if len(labels) == 2:
            a, b = labels
            identical = per_model[a] == per_model[b]
            print(f"{a}: {per_model[a]}")
            print(f"{b}: {per_model[b]}")
            print(f"\nPer-seed identical between models?  {identical}")
            print("→ " + ("STILL model-blind — scaffolding was not the (only) cause."
                          if identical else
                          "FIXED — reward now depends on the model. Instrument is valid; "
                          "re-run the Δ experiment with the slim agent next."))
    finally:
        env.close()


if __name__ == "__main__":
    main()
