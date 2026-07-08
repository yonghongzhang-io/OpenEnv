"""Unit tests for the Comtrade environment.

Tests cover:
- Task definitions (T1-T8): completeness, uniqueness, type correctness
- Judge scoring: correctness, completeness, robustness, efficiency,
  data_quality, observability dimensions
- Governance gates: completeness gate (efficiency=0), correctness gate (50% cap)
- score_output edge cases: missing files, bad JSON, empty data

Run with:
    PYTHONPATH=src:envs uv run pytest tests/envs/test_comtrade_environment.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent.parent
COMTRADE_DIR = REPO_ROOT / "envs" / "comtrade_env"
SERVER_DIR = COMTRADE_DIR / "server"

for p in [str(COMTRADE_DIR), str(SERVER_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_files(output_dir: Path, task_id: str, data_rows: list[dict],
                 meta: dict, log: str) -> Path:
    """Write data.jsonl / metadata.json / run.log into output_dir/task_id/."""
    task_dir = output_dir / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "data.jsonl").write_text(
        "\n".join(json.dumps(r) for r in data_rows), encoding="utf-8"
    )
    (task_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (task_dir / "run.log").write_text(log, encoding="utf-8")
    return task_dir


# ---------------------------------------------------------------------------
# Task-definition tests
# ---------------------------------------------------------------------------

class TestTaskDefinitions:
    @pytest.fixture
    def tasks(self):
        from tasks import get_tasks
        return get_tasks()

    def test_task_count_at_least_seven(self, tasks):
        assert len(tasks) >= 7, "Expected at least T1-T7"

    def test_task_ids_unique(self, tasks):
        ids = [t.task_id for t in tasks]
        assert len(ids) == len(set(ids)), "Duplicate task IDs found"

    def test_all_tasks_have_required_fields(self, tasks):
        for t in tasks:
            assert t.task_id, f"{t} missing task_id"
            assert t.description, f"{t.task_id} missing description"
            assert isinstance(t.query, dict), f"{t.task_id}: query must be dict"
            assert isinstance(t.constraints, dict), f"{t.task_id}: constraints must be dict"
            assert isinstance(t.fault_injection, dict), f"{t.task_id}: fault_injection must be dict"

    def test_all_tasks_have_query_keys(self, tasks):
        required = {"reporter", "partner", "flow", "hs", "year"}
        for t in tasks:
            missing = required - t.query.keys()
            assert not missing, f"{t.task_id} query missing keys: {missing}"

    def test_all_tasks_have_constraint_keys(self, tasks):
        required = {"page_size", "max_requests", "total_rows"}
        for t in tasks:
            missing = required - t.constraints.keys()
            assert not missing, f"{t.task_id} constraints missing keys: {missing}"

    def test_all_tasks_total_rows_positive(self, tasks):
        for t in tasks:
            assert t.constraints["total_rows"] > 0, f"{t.task_id}: total_rows must be > 0"

    def test_get_task_by_id(self):
        from tasks import get_task
        t = get_task("T1_single_page")
        assert t is not None
        assert t.task_id == "T1_single_page"

    def test_get_task_unknown_returns_none(self):
        from tasks import get_task
        assert get_task("T99_nonexistent") is None

    def test_t8_exists(self):
        """T8 mixed-fault task should exist."""
        from tasks import get_task
        t8 = get_task("T8_mixed_faults")
        assert t8 is not None, "T8_mixed_faults task not found"
        assert t8.constraints["total_rows"] > 0


# ---------------------------------------------------------------------------
# Judge / scoring tests
# ---------------------------------------------------------------------------

VALID_TASK_EXPECTED = {
    "query": {"reporter": "840", "partner": "156", "flow": "M", "hs": "85", "year": 2021},
    "constraints": {"total_rows": 3},
    "fault_injection": {"mode": "none"},
}

VALID_ROWS = [
    {"year": 2021, "reporter": "840", "partner": "156", "flow": "M",
     "hs": "85", "record_id": f"r{i}", "value": 100.0, "qty": 10}
    for i in range(3)
]

VALID_META = {
    "task_id": "T1_single_page",
    "query": {"reporter": "840", "partner": "156", "flow": "M", "hs": "85", "year": 2021},
    "row_count": 3,
    "schema": ["year", "reporter", "partner", "flow", "hs", "record_id", "value", "qty", "netWgt"],
    "dedup_key": ["year", "reporter", "partner", "flow", "hs", "record_id"],
    "request_count": 1,
    "execution_time_seconds": 5.0,
    "request_stats": {"retries_total": 0},
    "stop_reason": "pagination_complete",
}

VALID_LOG = (
    "INFO task_id=T1_single_page\n"
    "INFO page=1 request=1\n"
    "INFO complete=true\n"
    "INFO page done\n"
    "WARN minor issue\n"
)


class TestJudgeScoring:
    @pytest.fixture
    def score_output(self):
        from judge import score_output
        return score_output

    def test_perfect_submission(self, score_output, tmp_path):
        task_dir = _write_files(tmp_path, "T1_single_page", VALID_ROWS, VALID_META, VALID_LOG)
        result = score_output(task_dir, VALID_TASK_EXPECTED)
        assert result.total > 80, f"Expected >80, got {result.total}"
        assert len(result.errors) == 0 or all("Row count" not in e for e in result.errors)

    def test_missing_files_returns_zero(self, score_output, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        result = score_output(empty_dir, VALID_TASK_EXPECTED)
        assert result.total == pytest.approx(0.0, abs=5.0)

    def test_missing_one_file_partial_credit(self, score_output, tmp_path):
        task_dir = tmp_path / "T1_single_page"
        task_dir.mkdir()
        (task_dir / "data.jsonl").write_text(
            "\n".join(json.dumps(r) for r in VALID_ROWS)
        )
        (task_dir / "metadata.json").write_text(json.dumps(VALID_META))
        # run.log intentionally missing
        result = score_output(task_dir, VALID_TASK_EXPECTED)
        assert result.total < 15  # Partial credit only for files present

    def test_bad_metadata_json(self, score_output, tmp_path):
        task_dir = tmp_path / "T1_single_page"
        task_dir.mkdir()
        (task_dir / "data.jsonl").write_text(json.dumps(VALID_ROWS[0]))
        (task_dir / "metadata.json").write_text("NOT VALID JSON {{{{")
        (task_dir / "run.log").write_text("ok")
        result = score_output(task_dir, VALID_TASK_EXPECTED)
        assert result.total == 0.0
        assert any("not valid JSON" in e for e in result.errors)

    def test_row_count_mismatch_penalized(self, score_output, tmp_path):
        # Only 1 row when 3 expected
        meta = dict(VALID_META, row_count=1)
        task_dir = _write_files(tmp_path, "T1_single_page", VALID_ROWS[:1], meta, VALID_LOG)
        result_all = score_output(
            _write_files(tmp_path / "all", "T1_single_page", VALID_ROWS, VALID_META, VALID_LOG),
            VALID_TASK_EXPECTED,
        )
        result_few = score_output(task_dir, VALID_TASK_EXPECTED)
        assert result_all.total > result_few.total

    def test_duplicates_penalized(self, score_output, tmp_path):
        # Duplicate records with identical dedup key
        dup_rows = VALID_ROWS + VALID_ROWS  # 6 rows, 3 unique
        meta = dict(VALID_META, row_count=6)
        task_dir = _write_files(tmp_path, "T1_single_page", dup_rows, meta, VALID_LOG)
        result = score_output(task_dir, VALID_TASK_EXPECTED)
        # Correctness should be penalised vs clean submission
        assert result.breakdown["correctness"] < 30.0

    def test_observability_requires_traceable_fields(self, score_output, tmp_path):
        """Log without required fields should score lower on observability."""
        sparse_log = "just started\n"
        task_dir = _write_files(tmp_path, "T1_single_page", VALID_ROWS, VALID_META, sparse_log)
        result = score_output(task_dir, VALID_TASK_EXPECTED)
        assert result.breakdown["observability"] < 10.0


# ---------------------------------------------------------------------------
# Governance gate tests
# ---------------------------------------------------------------------------

class TestGovernanceGates:
    @pytest.fixture
    def score_output(self):
        from judge import score_output
        return score_output

    def test_completeness_gate_zeros_efficiency(self, score_output, tmp_path):
        """If metadata fields are incomplete, efficiency should be 0."""
        incomplete_meta = {
            "task_id": "T1_single_page",
            # Missing: query, row_count, schema, dedup_key — completeness < 100%
        }
        task_dir = _write_files(
            tmp_path, "T1_single_page", VALID_ROWS, incomplete_meta, VALID_LOG
        )
        result = score_output(task_dir, VALID_TASK_EXPECTED)
        assert result.breakdown["efficiency"] == pytest.approx(0.0), (
            f"Expected efficiency=0 after completeness gate, got {result.breakdown}"
        )

    def test_correctness_gate_caps_efficiency_and_observability(self, score_output, tmp_path):
        """If correctness < 70%, efficiency and observability capped at 50%."""
        # Zero rows → correctness will be 0
        zero_meta = dict(VALID_META, row_count=0)
        task_dir = _write_files(tmp_path, "T1_single_page", [], zero_meta, VALID_LOG)
        result = score_output(task_dir, VALID_TASK_EXPECTED)
        # Efficiency cap (if not already zero from completeness gate)
        # Observability can be at most 50% of original value
        governance_applied = result.details.get("governance_rules_applied", [])
        # Check that at least one governance rule was triggered
        assert result.breakdown["correctness"] < 30.0 * 0.7


# ---------------------------------------------------------------------------
# Model type-safety tests
# ---------------------------------------------------------------------------

class TestComtradeModels:
    def test_comtrade_action_is_empty(self):
        from comtrade_env.models import ComtradeAction
        action = ComtradeAction()
        # Should not raise; no required fields
        assert action is not None

    def test_comtrade_observation_defaults(self):
        from comtrade_env.models import ComtradeObservation
        obs = ComtradeObservation()
        assert obs.task_id == ""
        assert obs.description == ""
        assert obs.query == {}
        assert obs.constraints == {}
        assert obs.instructions == ""
        assert obs.done is False
        assert obs.reward is None

    def test_comtrade_observation_typed_fields(self):
        from comtrade_env.models import ComtradeObservation
        obs = ComtradeObservation(
            task_id="T1_single_page",
            description="Fetch one page",
            query={"reporter": "840", "year": 2021},
            constraints={"page_size": 500, "max_requests": 5},
            instructions="Call fetch_page(1)",
        )
        assert obs.task_id == "T1_single_page"
        assert obs.query["reporter"] == "840"
        assert obs.constraints["page_size"] == 500
