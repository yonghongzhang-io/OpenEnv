"""Smoke test: do GPT-5 (OpenAI) and Claude (Anthropic) complete a slim episode?

One slim-agent episode each on clean T3 (no adversary). Confirms the provider
auth, the reasoning-model token budget, and that they actually submit + score,
before committing to a multi-model run.
"""

from __future__ import annotations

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

PROBES = [
    ("https://api.openai.com/v1", "gpt-5", "OPENAI_API_KEY"),
    ("https://api.anthropic.com/v1", "claude-sonnet-4-6", "ANTHROPIC_API_KEY"),
]


def main() -> None:
    _load_env_file()
    from agent import LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()
    try:
        for base_url, model_id, key_env in PROBES:
            api_key = os.environ.get(key_env)
            if not api_key:
                print(f"[skip] {model_id}: {key_env} not set"); continue
            print(f"=== {model_id} (slim, T3, no adversary) ===")
            try:
                llm = LLMBackend.from_api(base_url, model_id, api_key=api_key)
                agent = SlimComtradeAgent(llm=llm, env_client=InProcessEnvClient(),
                                          max_steps=16, temperature=0.0)
                ep = agent.run_episode(task_id="T3_duplicates", seed=0)
                print(f"  reward={ep.reward:.3f} score={ep.score:.1f} steps={ep.steps} "
                      f"submitted={ep.submitted} err={ep.error}\n")
            except Exception as e:
                print(f"  ERROR: {type(e).__name__}: {str(e)[:200]}\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
