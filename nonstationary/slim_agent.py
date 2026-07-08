"""SlimComtradeAgent — a de-scaffolded agent so the REWARD depends on the MODEL.

The production ComtradeAgent auto-dedups, auto-drops-totals, auto-retries 429s
and auto-submits, so on simple tasks the LLM only pages through and every model
scores identically (verified: Qwen ≡ Llama byte-for-byte). This slim agent
removes ALL of that: the LLM must decide whether to retry a fault, must clean
the data (dedup + drop totals) itself, and must emit the final JSONL and call
submit_results on its own. On a small task (≈25 rows) this is tractable in
context, so the score now reflects the model's execution decisions.

Reuses LLMBackend + parse_tool_call from the production agent; nothing else.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_COMTRADE = Path(__file__).resolve().parent.parent / "envs" / "comtrade_env"
for p in (str(_COMTRADE), str(_COMTRADE / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent import LLMBackend, parse_tool_call  # noqa: E402  (reuse only these)

SYSTEM_PROMPT = """
You are a data-fetching agent for a paginated trade-data API. Emit exactly ONE
tool call per turn, formatted as:
<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>

Tools:
1. get_task_info()  -> query params, constraints, request budget.
2. fetch_page(page, page_size) -> {"rows":[...], "has_more": bool, ...}.
   The API is UNRELIABLE. It may return {"status":429 or 500, "retry":true} and
   NO rows. YOU decide whether to retry that page (call fetch_page again) or give
   up. Pages may contain DUPLICATE records and TOTALS rows ("is_total": true).
   NOTHING is cleaned for you.
3. submit_results(data_jsonl, metadata_json, run_log).
   - data_jsonl: every UNIQUE data record, one JSON object per line, with
     duplicates removed (dedup on year,reporter,partner,flow,hs,record_id) and
     all totals rows (is_total=true) DROPPED.
   - metadata_json: JSON string with keys task_id, query, row_count (= number of
     lines in data_jsonl), schema (list of field names), dedup_key (the 6 fields
     above), totals_handling {"enabled":true,"rows_dropped":N}.
   - run_log: a short execution log.

Fetch every page until has_more is false, clean the data YOURSELF, then submit.
Think in one short sentence, then emit exactly one tool call.
""".strip()


@dataclass
class SlimEpisode:
    reward: float = 0.0
    score: float = 0.0
    breakdown: dict = field(default_factory=dict)
    error: Optional[str] = None
    steps: int = 0
    submitted: bool = False


class SlimComtradeAgent:
    def __init__(self, llm: LLMBackend, env_client, max_steps: int = 14,
                 temperature: float = 0.0, max_tokens: Optional[int] = None,
                 verbose: bool = False):
        self.llm = llm
        self.env = env_client
        self.max_steps = max_steps
        self.temperature = temperature
        if max_tokens is None:
            # Reasoning models (no stop sequence) spend tokens on hidden reasoning
            # before any output, so they need a large budget or they truncate with
            # no tool call. Non-reasoning models stop early at </tool_call>, so a
            # high cap costs them nothing.
            # The submit_results call must carry the full cleaned JSONL (≈25 rows
            # ≈ 2-3k tokens), so the cap must be generous or submissions truncate
            # — which silently suppressed every non-reasoning model's score. The
            # </tool_call> stop sequence means short calls still end early, so a
            # high cap is free for them.
            mn = getattr(llm, "_model_name", "").lower()
            is_reasoning = any(k in mn for k in ("gpt-5", "o1", "o3", "thinking", "reason"))
            max_tokens = 8000 if is_reasoning else 4000
        self.max_tokens = max_tokens
        self.verbose = verbose

    def run_episode(self, task_id: str, seed: Optional[int] = None) -> SlimEpisode:
        obs = self.env.reset(task_id=task_id, seed=seed)
        meta = obs.get("metadata", {})
        briefing = (
            f"Task {meta.get('task_id')}. Query={json.dumps(meta.get('query', {}))}. "
            f"Constraints={json.dumps(meta.get('constraints', {}))}. "
            "Fetch all pages, clean the data yourself, then submit_results."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": briefing},
        ]
        ep = SlimEpisode()
        fetched_pages: dict = {}   # page -> has_more (successful fetches only)
        for step in range(self.max_steps):
            ep.steps = step + 1
            out = self.llm.generate(
                messages=messages, max_new_tokens=self.max_tokens,
                temperature=self.temperature, stop=["</tool_call>"],
            )
            if "<tool_call>" in out and "</tool_call>" not in out:
                out += "</tool_call>"
            messages.append({"role": "assistant", "content": out})
            if self.verbose:
                print(f"  [step {step+1}] {out[:240].replace(chr(10), ' ')}")

            call = parse_tool_call(out)
            if call is None:
                messages.append({"role": "user", "content":
                    "<tool_result>No valid tool call. Emit one "
                    "<tool_call>{\"name\":...,\"arguments\":...}</tool_call>.</tool_result>"})
                continue
            name, args = call

            if name == "submit_results":
                result = self.env.submit_results(
                    args.get("data_jsonl", ""),
                    args.get("metadata_json", args.get("metadata", "{}")),
                    args.get("run_log", ""),
                )
                ep.reward = float(result.get("reward", 0.0))
                ep.score = float(result.get("score", 0.0))
                ep.breakdown = result.get("breakdown", {})
                ep.submitted = True
                return ep

            hint = ""
            if name == "fetch_page":
                page = int(args.get("page", 1))
                # SINGLE attempt — no auto-retry. The model must decide to retry.
                res = self.env.call_tool("fetch_page", {
                    "page": page, "page_size": int(args.get("page_size", 10)),
                })
                # Minimal NAVIGATION hints only — the model still owns retry,
                # dedup, totals-drop and submit decisions.
                is_fault = isinstance(res, dict) and res.get("status") in (429, 500)
                if is_fault:
                    hint = (f" [hint: status {res.get('status')} on page {page}. "
                            "Decide: retry this page or move on.]")
                elif isinstance(res, dict) and "rows" in res:
                    already = page in fetched_pages
                    fetched_pages[page] = bool(res.get("has_more", False))
                    if not res.get("has_more", False):
                        hint = (" [hint: has_more is false — you have all pages. Now "
                                "dedup, drop is_total rows, and call submit_results.]")
                    elif already:
                        hint = (f" [hint: page {page} already fetched; fetch page "
                                f"{max(fetched_pages) + 1} next.]")
                    else:
                        hint = f" [hint: more pages remain; fetch page {page + 1} next.]"
            elif name == "get_task_info":
                res = self.env.get_task_info()
            else:
                res = {"error": f"unknown tool: {name}"}

            steps_left = self.max_steps - (step + 1)
            if steps_left <= 3:
                hint += f" [only {steps_left} steps left — submit_results soon.]"

            res_str = json.dumps(res, ensure_ascii=False)
            if len(res_str) > 3000:
                res_str = res_str[:3000] + "...(truncated)"
            messages.append({"role": "user", "content": f"<tool_result>{res_str}</tool_result>{hint}"})

        ep.error = "max_steps reached without submit_results"
        return ep
