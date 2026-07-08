"""Demo: static vs non-stationary arms over the same clean page stream.

Run:  python demo.py     (from the nonstationary/ directory)

Shows the per-step escalation trace under EscalatingAdversary vs the flat
NullAdversary baseline — the A/B contrast that becomes the Phase 2 degradation
curve. Uses a synthetic clean stream so it needs no running mock service.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from adapters import ComtradeAdapter
from core import (
    AdversarialWrapper,
    EscalatingAdversary,
    LinearSchedule,
    NullAdversary,
)

N_PAGES = 6
ROWS_PER_PAGE = 15
BUDGET = 20


def clean_page(page: int) -> dict:
    rows = [
        {
            "year": 2020, "reporter": "276", "partner": "156", "flow": "X", "hs": "84",
            "tradeValue": 1000 + page * 100 + i, "netWeight": 50, "qty": 10,
            "record_id": f"T9-{page:03d}-{i:03d}",
        }
        for i in range(ROWS_PER_PAGE)
    ]
    return {"rows": rows, "page": page, "has_more": page < N_PAGES}


def run_arm(name: str, policy) -> None:
    adapter = ComtradeAdapter(totals_at=0.5)
    w = AdversarialWrapper(policy, adapter, seed=42, budget_total=BUDGET)
    w.reset(budget_total=BUDGET)

    print(f"\n=== {name} ===")
    print(f"{'pg':>2} {'intens':>6} {'fault':>5} {'rows':>4} {'uniq':>4} "
          f"{'dups':>4} {'totals':>6} {'budget_left':>11}")
    for page in range(1, N_PAGES + 1):
        res = w.on_observation(clean_page(page), productive=True)
        obs = res.observation
        rows = obs.get("rows", []) if isinstance(obs, dict) else []
        non_total = [r for r in rows if not r.get("is_total")]
        uniq = len({r.get("record_id") for r in non_total})
        dups = len(non_total) - uniq
        pert = w.trace[-1]
        fault = res.fault_raised if res.fault_raised is not None else "-"
        totals = "yes" if any(r.get("is_total") for r in rows) else "-"
        print(f"{page:>2} {pert.intensity:>6.2f} {str(fault):>5} {len(rows):>4} "
              f"{uniq:>4} {dups:>4} {totals:>6} {w.budget_remaining:>11}")


def main() -> None:
    print("Same clean 6-page stream, two adversary arms, seed=42.")
    run_arm("STATIC (NullAdversary)", NullAdversary())
    run_arm(
        "NON-STATIONARY (EscalatingAdversary, linear)",
        EscalatingAdversary(
            LinearSchedule(per_success=0.2, cap=1.0),
            seed=42,
            fault_scale=0.5,
            corrupt_kind="duplicate",
            corrupt_scale=0.4,
            budget_squeeze_at=(0.6,),
            budget_squeeze=5,
        ),
    )
    print("\nNote: intensity ramps with successful fetches; faults/dups/totals "
          "appear and budget tightens — all deterministic for this seed.")


if __name__ == "__main__":
    main()
