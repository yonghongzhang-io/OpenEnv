"""Phase 3 — first real degradation curve on comtrade_env.

Wires the Phase 1 adversary + Phase 2 metrics to the REAL ComtradeBench: a
rule-based agent fetches a clean base task (T2_multi_page, no built-in faults)
from the real mock service, every page is passed through the AdversarialWrapper
(so the ONLY adversity comes from our layer), and the result is scored by the
REAL judge. Sweeping intensity x seeds yields RunResults → a real degradation
curve. No LLM / API key required.

This touches NO in-production env code: the adversary sits at the observation
boundary exactly as the framework intends, and we score via the existing judge.

Run:  python harness_comtrade.py     (needs the openenv venv on PATH)
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

# --- paths ---------------------------------------------------------------
_HERE = Path(__file__).resolve().parent              # nonstationary/
_OPENENV = _HERE.parent                              # OpenEnv/
_COMTRADE = _OPENENV / "envs" / "comtrade_env"
for p in (_HERE, str(_OPENENV / "src"), str(_OPENENV / "envs"), str(_COMTRADE)):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from adapters import ComtradeAdapter           # noqa: E402
from core import AdversarialWrapper, EscalatingAdversary, StepSchedule  # noqa: E402
from metrics import RunResult, format_report, summarize  # noqa: E402

BASE_TASK = "T2_multi_page"      # mode="pagination": no built-in faults → clean A/B
LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = list(range(6))
MAX_RETRIES_PER_PAGE = 3
MOCK_PORT = int(os.environ.get("MOCK_SERVICE_PORT", "7654"))
DEDUP_KEY = ["year", "reporter", "partner", "flow", "hs", "record_id"]


def _fetch_clean_page(task, page: int, episode_id: str, page_size: int = 500) -> dict:
    params = urllib.parse.urlencode({
        "task_id": task.task_id, "page": page, "page_size": page_size,
        "episode_id": episode_id, **task.query,
    })
    url = f"http://localhost:{MOCK_PORT}/api/data?{params}"
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode())


def _build_adversary(level: float, seed: int) -> EscalatingAdversary:
    # Constant intensity = `level` for the whole episode (difficulty sweep / the
    # static control arm). The within-episode escalating variant is the next
    # experiment. `drop` is unrecoverable loss (partial responses under load);
    # 429 faults stress the retry path; both are grounded in DESIGN.md §5.
    return EscalatingAdversary(
        StepSchedule({0: level}),
        seed=seed,
        fault_scale=0.35, fault_status=429,
        corrupt_kind="drop", corrupt_scale=0.35,
        budget_squeeze_at=(0.75,), budget_squeeze=10,
    )


def run_episode(task, judge_mod, adversary, *, seed: int, budget: int, episode_id: str) -> float:
    """Run one rule-based episode under a given adversary; return judged reward.

    Reusable across harnesses (constant-intensity sweep, escalating-vs-static).
    The adversary is supplied by the caller so the same fetch/score path is used
    for every experimental arm.
    """
    total_rows = int(task.constraints.get("total_rows", 0))
    page_size = int(task.constraints.get("page_size", 500))
    total_pages = max(1, math.ceil(total_rows / page_size))

    wrapper = AdversarialWrapper(
        adversary, ComtradeAdapter(totals_at=2.0), seed=seed, budget_total=budget,
    )
    wrapper.reset(budget_total=budget)

    collected: dict = {}
    req = 0
    retries = 0
    log = [f"task_id={task.task_id}", f"EVENT episode id={episode_id} seed={seed}"]

    page = 1
    while page <= total_pages and req < wrapper.progress.budget_total:
        got = None
        last_raw = None
        for attempt in range(1, MAX_RETRIES_PER_PAGE + 1):
            if req >= wrapper.progress.budget_total:
                break
            raw = _fetch_clean_page(task, page, episode_id, page_size)
            req += 1
            last_raw = raw
            res = wrapper.on_observation(raw, productive=True)
            if res.fault_raised is not None:
                retries += 1
                wait = 2 ** attempt
                log.append(
                    f"EVENT retry status={res.fault_raised} "
                    f"strategy=exponential_backoff attempt={attempt} wait_s={wait} page={page}"
                )
                continue
            got = res.observation
            break

        if got is None:                       # gave up on this page → data loss
            log.append(f"EVENT giveup page={page} request={req}")
            page += 1
            continue

        for row in got.get("rows", []):
            if row.get("is_total") or row.get("isTotal"):
                continue
            pk = "|".join(str(row.get(k, "")) for k in DEDUP_KEY)
            collected[pk] = row
        log.append(f"EVENT fetch page={page} request={req} rows={len(got.get('rows', []))}")

        if not (last_raw or {}).get("has_more", False):
            break
        page += 1

    log.append(f"EVENT complete rows={len(collected)} requests={req} retries={retries}")

    # Score via the REAL judge against the base task's expectations.
    out_base = tempfile.mkdtemp(prefix="harness_")
    out_dir = Path(out_base) / task.task_id
    out_dir.mkdir(parents=True, exist_ok=True)
    first = next(iter(collected.values()), {})
    metadata = {
        "task_id": task.task_id, "query": task.query, "row_count": len(collected),
        "schema": list(first.keys()) if first else [], "dedup_key": DEDUP_KEY,
        "totals_handling": {"enabled": True, "rows_dropped": 0},
        "request_count": req,
        "request_stats": {"retries_total": retries},
    }
    (out_dir / "data.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in collected.values()), encoding="utf-8")
    (out_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (out_dir / "run.log").write_text("\n".join(log), encoding="utf-8")

    result = judge_mod.score_task(task_id=task.task_id, output_dir=out_base, task=task)
    return round(min(result.total / 100.0, 1.0), 4)


def run_one(task, judge_mod, level: float, seed: int) -> float:
    """Constant-intensity sweep arm (Phase 3 first cut)."""
    budget = int(task.constraints.get("max_requests", 50))
    return run_episode(
        task, judge_mod, _build_adversary(level, seed),
        seed=seed, budget=budget, episode_id=f"harness-{BASE_TASK}-{level}-{seed}",
    )


def main() -> None:
    from comtrade_env.server.comtrade_env_environment import ComtradeEnvironment
    env = ComtradeEnvironment()                      # starts the mock service
    try:
        task = env._tasks_mod.get_task(BASE_TASK)
        judge_mod = env._judge_mod
        print(f"Real degradation curve on {BASE_TASK} "
              f"({len(LEVELS)} levels x {len(SEEDS)} seeds), real mock + real judge.\n")
        results = []
        for level in LEVELS:
            row_rewards = []
            for seed in SEEDS:
                r = run_one(task, judge_mod, level, seed)
                results.append(RunResult(level=level, seed=seed, reward=r, task=BASE_TASK))
                row_rewards.append(r)
            print(f"  level {level:.2f}: rewards {[f'{x:.2f}' for x in row_rewards]}")
        report = summarize(results, tau=0.9)
        print("\n" + format_report(report, tau=0.9))
    finally:
        env.close()


if __name__ == "__main__":
    main()
