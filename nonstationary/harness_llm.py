"""Phase 3 payoff experiment — non-stationarity penalty for an ADAPTIVE LLM agent.

The rule-based harness showed Δ≈0 under linear harm (a memoryless agent is
invariant to difficulty ordering at matched integral). The hypothesis is that an
LLM agent, whose strategy depends on the trajectory, shows Δ>0: escalating
difficulty hurts more than the SAME average difficulty held constant.

Design (matched-mean, identical to harness_nonstationary):
    escalating(0→c)   vs   constant@mean(= c*(P+1)/(2P))
on the real comtrade_env via an AdversarialEnvClient that perturbs each
fetch_page result before the LLM sees it. Scored by the real judge.

Cost-bounded first cut: one model, 2 arms, a few seeds. Reads provider keys from
comtrade_env/.env (values never printed).

Run:  python harness_llm.py --provider groq --seeds 3
"""

from __future__ import annotations

import argparse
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

from adapters import ComtradeAdapter  # noqa: E402
from core import AdversarialWrapper  # noqa: E402
from harness_nonstationary import make_adversary  # noqa: E402

BASE_TASK = "T2_multi_page"

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile", "GROQ_API_KEY"),
    "together": ("https://api.together.xyz/v1", "Qwen/Qwen2.5-7B-Instruct-Turbo", "TOGETHER_API_KEY"),
    "kimi": ("https://api.moonshot.cn/v1", "moonshot-v1-128k", "KIMI_API_KEY"),
}


def _load_env_file() -> None:
    """Load comtrade_env/.env into os.environ (values never printed)."""
    env_path = _COMTRADE / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class AdversarialEnvClient:
    """Wraps InProcessEnvClient and perturbs each successful fetch_page result
    through the adversary before the LLM sees it. Faults are surfaced with the
    real env's {status,retry} contract so the agent's existing retry loop fires.
    Everything else (get_task_info, submit_results, scoring) passes through, so
    the REAL judge scores the episode.

    Budget semantics (the piece that makes trajectory matter at matched mean):
      - The wrapper budget is the tighter of the task's max_requests and the
        harness-supplied budget_total; a budget squeeze (Perturbation with
        budget_delta<0) shrinks it mid-episode.
      - EVERY fetch — clean or faulted — consumes wrapper budget, exactly like
        a real API bills 429s against the caller's quota.
      - Once exhausted, fetch_page is refused with the env's own budget-error
        contract, so the agent must submit with whatever it has.
      - `requests_remaining` is surfaced on every fetch result (the moral
        equivalent of an X-RateLimit-Remaining header), so an adaptive agent
        CAN see the squeeze coming — what we measure is whether it reacts.
    """

    BUDGET_ERROR = "Request limit exceeded for this episode."

    def __init__(self, inner, wrapper: AdversarialWrapper):
        self.inner = inner
        self.wrapper = wrapper

    def reset(self, task_id=None, seed=None):
        obs = self.inner.reset(task_id=task_id, seed=seed)
        env_budget = int(obs.get("metadata", {}).get("constraints", {}).get("max_requests", 50))
        own = self.wrapper._budget_total
        # Tighter of task budget and harness budget — never LOOSER than the env.
        self.wrapper.reset(budget_total=min(env_budget, own) if own > 0 else env_budget)
        # Show the agent the EFFECTIVE budget, not the env default, so its plan
        # (and the briefing built from this metadata) matches what is enforced.
        meta = obs.get("metadata")
        if isinstance(meta, dict):
            constraints = dict(meta.get("constraints") or {})
            constraints["max_requests"] = self.wrapper.progress.budget_total
            meta["constraints"] = constraints
        return obs

    def call_tool(self, name, args):
        if name == "fetch_page":
            if self.wrapper.budget_remaining <= 0:
                return {"error": self.BUDGET_ERROR, "requests_remaining": 0}
            raw = self.inner.call_tool(name, args)
            clean = (isinstance(raw, dict) and "rows" in raw
                     and not raw.get("error") and raw.get("status") not in (429, 500))
            if clean:
                out = self.wrapper.on_observation(raw, productive=True).observation
            else:
                # Env-level fault/error: bill it against the quota, count it as
                # a failure, pass it through unperturbed (no double-faulting).
                self.wrapper.on_passthrough(failure=True)
                out = raw
            if isinstance(out, dict):
                out["requests_remaining"] = self.wrapper.budget_remaining
            return out
        return self.inner.call_tool(name, args)

    def get_task_info(self):
        info = self.inner.get_task_info()
        if isinstance(info, dict) and "error" not in info:
            info["requests_remaining"] = self.wrapper.budget_remaining
            constraints = dict(info.get("constraints") or {})
            constraints["max_requests"] = self.wrapper.progress.budget_total
            info["constraints"] = constraints
        return info

    def fetch_page(self, page=1, page_size=500):
        return self.call_tool("fetch_page", {"page": page, "page_size": page_size})

    def submit_results(self, *a, **k):
        return self.inner.submit_results(*a, **k)

    def wait_until_ready(self, *a, **k):
        return self.inner.wait_until_ready(*a, **k)

    def state(self):
        return self.inner.state()


def run_llm_episode(llm, ComtradeAgent, InProcessEnvClient, kind, c, pages, seed, max_steps, regime):
    inner = InProcessEnvClient()
    wrapper = AdversarialWrapper(
        make_adversary(kind, c, pages, seed, regime=regime),
        ComtradeAdapter(totals_at=2.0), seed=seed, budget_total=50,
    )
    client = AdversarialEnvClient(inner, wrapper)
    agent = ComtradeAgent(llm=llm, env_client=client, max_steps=max_steps, temperature=0.0)
    ep = agent.run_episode(task_id=BASE_TASK, seed=seed)
    return float(ep.reward)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq", choices=list(PROVIDERS))
    ap.add_argument("--c", type=float, default=1.0, help="escalation target")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--regime", default="observable",
                    choices=["observable", "linear"],
                    help="observable=429+duplicates (probes LLM adaptation); "
                         "linear=silent drop (invisible to agent)")
    args = ap.parse_args()

    _load_env_file()
    api_url, model, key_name = PROVIDERS[args.provider]
    api_key = os.environ.get(key_name)
    if not api_key:
        sys.exit(f"ERROR: {key_name} not set (looked in comtrade_env/.env).")

    from agent import ComtradeAgent, LLMBackend
    from env_client import InProcessEnvClient
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment

    env = ComtradeEnvironment()  # starts the mock service once
    try:
        task = env._tasks_mod.get_task(BASE_TASK)
        pages = max(1, math.ceil(
            int(task.constraints["total_rows"]) / int(task.constraints["page_size"])))
        llm = LLMBackend.from_api(api_url, model, api_key=api_key)
        seeds = list(range(args.seeds))
        c = args.c
        mean_level = c * (pages + 1) / (2 * pages)
        print(f"LLM non-stationarity: model={model} | base={BASE_TASK} ({pages} pages) "
              f"| regime={args.regime} | c={c} (constant@mean={mean_level:.2f}) "
              f"| {len(seeds)} seeds/arm\n")

        rewards = {"escalating": [], "constant_mean": []}
        for kind in ("escalating", "constant_mean"):
            for seed in seeds:
                r = run_llm_episode(llm, ComtradeAgent, InProcessEnvClient,
                                    kind, c, pages, seed, args.max_steps, args.regime)
                rewards[kind].append(r)
                print(f"  {kind:<14} seed={seed}  reward={r:.3f}")

        esc, cm = rewards["escalating"], rewards["constant_mean"]
        delta = mean(cm) - mean(esc)
        print(f"\n  escalating(0→{c})   mean={mean(esc):.3f}  worst={min(esc):.3f}")
        print(f"  constant@mean({mean_level:.2f}) mean={mean(cm):.3f}  worst={min(cm):.3f}")
        print(f"\n  non-stationarity penalty  Δ = {delta:+.3f}  "
              f"(Δ>0 → trajectory hurts the LLM beyond matched average difficulty)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
