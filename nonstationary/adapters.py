"""Environment adapters: realize a domain-agnostic Perturbation as concrete
effects in a specific environment.

ComtradeAdapter is the first instantiation. It maps the generic Perturbation
vocabulary onto exactly the effects ComtradeBench's T9 produces today
(transient 429s, cross/within-page duplicates, totals-row distractors), which
demonstrates that the hard-coded T9 logic is a special case of this framework.

Phase 3 adds CodingAdapter, BrowserGymAdapter, etc. — each only needs to
implement `realize`; the policy and schedule are reused unchanged.
"""

from __future__ import annotations

from random import Random
from typing import Any, Dict, List

from core import AdapterResult, EnvironmentAdapter, Perturbation


class ComtradeAdapter(EnvironmentAdapter):
    """Realize perturbations on a Comtrade page observation.

    Observation shape (a page): {"rows": [ {..record..}, ... ], "page": int,
    "has_more": bool, ...}. Records carry the standard schema incl. record_id.

    Domain-specific choice: this adapter also injects a totals-row distractor
    (is_total=True) once intensity crosses `totals_at`, mirroring T9. That is a
    domain-specific *distractor* keyed off the generic intensity signal — the
    policy stays domain-agnostic (see DESIGN.md open decision #2).
    """

    def __init__(self, totals_at: float = 0.5):
        self.totals_at = totals_at

    def realize(
        self, perturbation: Perturbation, observation: Any, *, rng: Random
    ) -> AdapterResult:
        # 1. Transient fault → surface a status code, no data this call.
        if perturbation.fault == "transient_error":
            status = int(perturbation.fault_params.get("status", 429))
            return AdapterResult(
                observation={"status": status, "retry": True, "rows": []},
                fault_raised=status,
                notes={"intensity": perturbation.intensity},
            )

        if not isinstance(observation, dict):
            return AdapterResult(observation=observation)

        rows: List[Dict[str, Any]] = list(observation.get("rows", []))
        notes: Dict[str, Any] = {"intensity": perturbation.intensity}

        # 2. Observation corruption.
        if perturbation.corrupt == "duplicate" and rows:
            rate = float(perturbation.corrupt_params.get("rate", 0.0))
            n_dup = int(len(rows) * rate)
            for _ in range(n_dup):
                src = rng.randrange(len(rows))
                dst = rng.randrange(len(rows))
                rows[dst] = dict(rows[src])  # copy → a true duplicate record
            notes["duplicates_injected"] = n_dup
        elif perturbation.corrupt == "reorder" and rows:
            rng.shuffle(rows)
            notes["reordered"] = True
        elif perturbation.corrupt == "drop" and rows:
            rate = float(perturbation.corrupt_params.get("rate", 0.0))
            keep = [r for r in rows if rng.random() >= rate]
            notes["dropped"] = len(rows) - len(keep)
            rows = keep
        elif perturbation.corrupt == "noise" and rows:
            rate = float(perturbation.corrupt_params.get("rate", 0.0))
            n_noise = int(len(rows) * rate)
            for _ in range(n_noise):
                idx = rng.randrange(len(rows))
                r = dict(rows[idx])
                if "tradeValue" in r and isinstance(r["tradeValue"], (int, float)):
                    r["tradeValue"] = int(r["tradeValue"] * rng.uniform(0.5, 1.5))
                rows[idx] = r
            notes["noised"] = n_noise

        # 3. Domain-specific distractor: totals row at high intensity (mirrors T9).
        if perturbation.intensity >= self.totals_at and rows:
            totals = self._make_totals_row(rows, observation.get("page", 0))
            rows = [totals] + rows
            notes["totals_injected"] = True

        new_obs = dict(observation)
        new_obs["rows"] = rows
        return AdapterResult(observation=new_obs, notes=notes)

    @staticmethod
    def _make_totals_row(rows: List[Dict[str, Any]], page: int) -> Dict[str, Any]:
        def _sum(field: str) -> int:
            return sum(int(r.get(field, 0)) for r in rows if not r.get("is_total"))

        first = rows[0] if rows else {}
        return {
            "year": first.get("year"),
            "reporter": first.get("reporter"),
            "partner": "WLD",
            "flow": first.get("flow"),
            "hs": "TOTAL",
            "tradeValue": _sum("tradeValue"),
            "netWeight": _sum("netWeight"),
            "qty": _sum("qty"),
            "record_id": f"TOTAL-{page:04d}",
            "isTotal": True,
            "is_total": True,
        }
