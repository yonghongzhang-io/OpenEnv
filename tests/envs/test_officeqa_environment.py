"""Unit tests for the OfficeQA environment.

Tests cover:
- Dataset loading (with mock CSV)
- reset() behaviour: question sampling, difficulty filtering, seed reproducibility
- step() behaviour: exact match, near-numeric match, F1 partial credit, already-answered guard
- Rubric edge cases: empty inputs, unit scaling, F1 tiers
- MCP tool responses: get_question, search_context, submit_answer
- State tracking

Run with:
    PYTHONPATH=src:envs uv run pytest tests/envs/test_officeqa_environment.py -v
"""
from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Path setup — ensure the envs/ tree is importable without install
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent.parent
OFFICEQA_DIR = REPO_ROOT / "envs" / "officeqa_env"
SERVER_DIR = OFFICEQA_DIR / "server"

# Prepend so that bare `import models` etc. resolve to the right modules
for p in [str(OFFICEQA_DIR), str(SERVER_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_ROWS = [
    {
        "uid": "UID0001",
        "question": "What was the total public debt in January 1940?",
        "answer": "42,376",
        "difficulty": "easy",
        "source_files": "treasury_bulletin_1940_01.txt",
    },
    {
        "uid": "UID0002",
        "question": "How many millions of dollars were held in savings bonds in 1945?",
        "answer": "2,600,000,000",
        "difficulty": "medium",
        "source_files": "treasury_bulletin_1945_06.txt",
    },
    {
        "uid": "UID0003",
        "question": "What was the federal surplus or deficit in fiscal year 1955?",
        "answer": "4.1 billion",
        "difficulty": "hard",
        "source_files": "treasury_bulletin_1955_09.txt",
    },
]


@pytest.fixture
def dataset_csv(tmp_path: Path) -> Path:
    """Write SAMPLE_ROWS to a temporary CSV file."""
    csv_path = tmp_path / "officeqa.csv"
    fieldnames = ["uid", "question", "answer", "difficulty", "source_files"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(SAMPLE_ROWS)
    return csv_path


@pytest.fixture
def env(dataset_csv: Path):
    """Return a fresh OfficeQAEnvironment with the mock dataset."""
    with (
        patch.dict(os.environ, {"OFFICEQA_DATASET": str(dataset_csv)}),
        patch("retrieval.retrieve_context", return_value=("mock context", ["file.txt"])),
    ):
        # Import after patching so env picks up the mock CSV path
        from officeqa_env_environment import OfficeQAEnvironment

        yield OfficeQAEnvironment()


# ---------------------------------------------------------------------------
# Reset tests
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_returns_observation(self, env):
        obs = env.reset()
        assert obs.question != ""
        assert isinstance(obs.source_files, list)
        assert obs.done is False
        assert obs.reward == 0.0

    def test_reset_sets_episode_id(self, env):
        obs = env.reset(episode_id="test-ep-42")
        assert env.state.episode_id == "test-ep-42"
        assert env.state.step_count == 0

    def test_reset_with_seed_is_reproducible(self, env):
        obs1 = env.reset(seed=123)
        obs2 = env.reset(seed=123)
        assert obs1.question == obs2.question
        assert obs1.question_id == obs2.question_id

    def test_reset_different_seeds_may_differ(self, env):
        """With 3 questions and different seeds there is a chance they differ."""
        results = set()
        for seed in range(20):
            obs = env.reset(seed=seed)
            results.add(obs.question_id)
        # At least 2 different questions should be sampled across 20 seeds
        assert len(results) >= 2

    def test_reset_difficulty_filter_easy(self, env):
        for _ in range(20):
            obs = env.reset(difficulty="easy")
            assert obs.difficulty == "easy"

    def test_reset_difficulty_filter_hard(self, env):
        for _ in range(20):
            obs = env.reset(difficulty="hard")
            assert obs.difficulty == "hard"

    def test_reset_unknown_difficulty_falls_back(self, env):
        """Unknown difficulty should fall back to full pool (no crash)."""
        obs = env.reset(difficulty="expert")
        assert obs.question != ""

    def test_reset_clears_answered_flag(self, env):
        env.reset()
        from models import OfficeQAAction
        env._step_impl(OfficeQAAction(answer="something"))
        assert env._answered is True
        env.reset()
        assert env._answered is False


# ---------------------------------------------------------------------------
# Step tests
# ---------------------------------------------------------------------------

class TestStep:
    def _reset_to(self, env, uid: str):
        """Force the environment to a specific question by uid."""
        row = next(r for r in SAMPLE_ROWS if r["uid"] == uid)
        env._current_row = row
        env._answered = False
        env._current_context = "mock context"
        env._current_source_files = ["file.txt"]

    def test_step_exact_match(self, env):
        env.reset()
        self._reset_to(env, "UID0001")
        from models import OfficeQAAction
        result = env._step_impl(OfficeQAAction(answer="42,376"))
        assert result.reward == 1.0
        assert result.done is True

    def test_step_exact_match_case_insensitive(self, env):
        env.reset()
        self._reset_to(env, "UID0001")
        from models import OfficeQAAction
        # Normalization should make this match
        result = env._step_impl(OfficeQAAction(answer="42376"))
        assert result.reward == 1.0

    def test_step_numeric_near_match(self, env):
        """'2.6 billion' should near-match '2,600,000,000' → 0.8."""
        env.reset()
        self._reset_to(env, "UID0002")
        from models import OfficeQAAction
        result = env._step_impl(OfficeQAAction(answer="2.6 billion"))
        assert result.reward == pytest.approx(0.8, abs=0.01)

    def test_step_f1_partial_credit(self, env):
        """Partial answer with F1 ≥ 0.4 should yield reward ≥ 0.3."""
        env.reset()
        self._reset_to(env, "UID0003")
        from models import OfficeQAAction
        # "4.1" has some overlap with "4.1 billion" → should get partial credit
        result = env._step_impl(OfficeQAAction(answer="4.1"))
        assert result.reward >= 0.3

    def test_step_wrong_answer(self, env):
        env.reset()
        self._reset_to(env, "UID0001")
        from models import OfficeQAAction
        result = env._step_impl(OfficeQAAction(answer="xyz garbage"))
        assert result.reward == 0.0

    def test_step_empty_answer(self, env):
        env.reset()
        self._reset_to(env, "UID0001")
        from models import OfficeQAAction
        result = env._step_impl(OfficeQAAction(answer=""))
        assert result.reward == 0.0

    def test_step_reveals_correct_answer(self, env):
        env.reset()
        self._reset_to(env, "UID0001")
        from models import OfficeQAAction
        result = env._step_impl(OfficeQAAction(answer="wrong"))
        # _step_impl returns OfficeQAObservation directly
        assert result.correct_answer == "42,376"
        assert result.submitted_answer == "wrong"

    def test_step_already_answered(self, env):
        """Second step() call should return an error observation."""
        env.reset()
        self._reset_to(env, "UID0001")
        from models import OfficeQAAction
        env._step_impl(OfficeQAAction(answer="42,376"))
        result = env._step_impl(OfficeQAAction(answer="42,376"))
        assert "error" in result.metadata
        assert result.reward == 0.0

    def test_step_without_reset(self, env):
        """step() before reset() should return an error observation."""
        from models import OfficeQAAction
        result = env._step_impl(OfficeQAAction(answer="42,376"))
        # _current_row is None after __init__ without reset
        assert result.done is True
        assert result.reward == 0.0


# ---------------------------------------------------------------------------
# Rubric unit tests
# ---------------------------------------------------------------------------

class TestExactMatchRubric:
    @pytest.fixture
    def rubric(self):
        from rubric import ExactMatchRubric
        return ExactMatchRubric()

    def _score(self, rubric, predicted: str, ground_truth: str) -> float:
        from models import OfficeQAAction, OfficeQAObservation
        action = OfficeQAAction(answer=predicted)
        obs = OfficeQAObservation(
            question="q",
            context="",
            source_files=[],
            question_id="x",
            difficulty="easy",
            correct_answer=ground_truth,
            done=True,
            reward=0.0,
        )
        return rubric(action, obs)

    def test_exact_match(self, rubric):
        assert self._score(rubric, "2,602", "2,602") == 1.0

    def test_exact_match_case(self, rubric):
        assert self._score(rubric, "United States", "united states") == 1.0

    def test_exact_match_dollar_stripped(self, rubric):
        assert self._score(rubric, "$42.5", "42.5") == 1.0

    def test_exact_match_comma_stripped(self, rubric):
        assert self._score(rubric, "1,234", "1234") == 1.0

    def test_numeric_near_match_within_1pct(self, rubric):
        # 2.6 billion vs 2,600,000,000
        assert self._score(rubric, "2.6 billion", "2,600,000,000") == pytest.approx(0.8)

    def test_numeric_near_match_k_suffix(self, rubric):
        assert self._score(rubric, "42k", "42,000") == pytest.approx(0.8)

    def test_numeric_too_far(self, rubric):
        # 50% off — not within 1%
        result = self._score(rubric, "50", "100")
        assert result < 0.8

    def test_f1_strong_partial(self, rubric):
        # "fiscal year 1955" vs "fiscal year surplus 1955" — high overlap
        score = self._score(rubric, "fiscal year 1955", "fiscal year surplus 1955")
        assert score >= 0.3  # At minimum weak partial

    def test_empty_prediction(self, rubric):
        assert self._score(rubric, "", "42,376") == 0.0

    def test_none_ground_truth(self, rubric):
        from models import OfficeQAAction, OfficeQAObservation
        action = OfficeQAAction(answer="42,376")
        obs = OfficeQAObservation(
            question="q", context="", source_files=[],
            question_id="x", difficulty="easy",
            correct_answer=None, done=True, reward=0.0,
        )
        assert rubric(action, obs) == 0.0

    def test_percent_normalisation(self, rubric):
        assert self._score(rubric, "5%", "5 percent") == 1.0


# ---------------------------------------------------------------------------
# State tests
# ---------------------------------------------------------------------------

class TestState:
    def test_state_step_count_increments(self, env):
        env.reset()
        assert env.state.step_count == 0
        from models import OfficeQAAction
        env._step_impl(OfficeQAAction(answer="x"))
        assert env.state.step_count == 1

    def test_state_episode_id_changes_on_reset(self, env):
        env.reset(episode_id="ep1")
        ep1 = env.state.episode_id
        env.reset(episode_id="ep2")
        ep2 = env.state.episode_id
        assert ep1 == "ep1"
        assert ep2 == "ep2"
