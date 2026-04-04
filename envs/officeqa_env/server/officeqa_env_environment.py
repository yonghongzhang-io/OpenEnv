"""OfficeQA Environment Implementation.

An RL environment that presents U.S. Treasury Bulletin Q&A tasks.
The agent receives a question + retrieved document context as observation,
submits an answer, and receives a reward based on exact-match scoring.

Dataset: 790 questions drawn from the OfficeQA benchmark.
Documents: 697 U.S. Treasury Bulletin files (1939-2025).

Reward:
  1.0  — exact match after normalization
  0.8  — numerically within 1% of ground truth
  0.0  — incorrect
"""

from __future__ import annotations

import csv
import logging
import os
import random
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

from models import OfficeQAAction, OfficeQAObservation
from retrieval import retrieve_context
from rubric import ExactMatchRubric

logger = logging.getLogger(__name__)

DATASET_PATH = os.environ.get(
    "OFFICEQA_DATASET",
    str(Path(__file__).parent.parent / "data" / "officeqa.csv"),
)


def _load_dataset(path: str) -> list[dict]:
    """Load the OfficeQA CSV dataset."""
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        logger.info(f"Loaded {len(rows)} questions from {path}")
    except OSError as e:
        logger.error(f"Cannot load dataset from {path}: {e}")
    return rows


class OfficeQAEnvironment(Environment):
    """RL environment for U.S. Treasury Bulletin question answering.

    Each episode presents one question. The agent retrieves context and
    submits an answer to receive a reward.

    Example:
        >>> env = OfficeQAEnvironment()
        >>> obs = env.reset()
        >>> print(obs.question)
        >>> # Agent reads obs.context and submits an answer
        >>> result = env.step(OfficeQAAction(answer="2,602"))
        >>> print(result.reward)  # 1.0 if correct
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._rubric = ExactMatchRubric()
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._dataset = _load_dataset(DATASET_PATH)
        self._current_row: dict | None = None
        self._answered = False

        if not self._dataset:
            logger.warning("Dataset is empty — environment will return empty observations.")

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        difficulty: Optional[str] = None,
        **kwargs: Any,
    ) -> OfficeQAObservation:
        """Start a new episode by sampling a question.

        Args:
            seed: Optional random seed for reproducibility.
            episode_id: Optional episode identifier.
            difficulty: Filter by difficulty ('easy', 'medium', 'hard').

        Returns:
            Observation containing the question and retrieved context.
        """
        if seed is not None:
            random.seed(seed)

        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        self._answered = False

        pool = self._dataset
        if difficulty:
            pool = [r for r in pool if r.get("difficulty", "").lower() == difficulty.lower()]
        if not pool:
            pool = self._dataset

        self._current_row = random.choice(pool) if pool else None

        if self._current_row is None:
            return OfficeQAObservation(
                question="No questions available.",
                context="",
                source_files=[],
                question_id="",
                difficulty="",
                done=False,
                reward=0.0,
            )

        question = self._current_row.get("question", "")
        hint_files_raw = self._current_row.get("source_files", "")
        hint_files = [f.strip() for f in hint_files_raw.split(",") if f.strip()] if hint_files_raw else []

        context, source_names = retrieve_context(question, hint_files=hint_files)

        return OfficeQAObservation(
            question=question,
            context=context,
            source_files=source_names,
            question_id=self._current_row.get("uid", ""),
            difficulty=self._current_row.get("difficulty", ""),
            done=False,
            reward=0.0,
        )

    def step(self, action: OfficeQAAction) -> OfficeQAObservation:  # type: ignore[override]
        """Evaluate the agent's answer.

        Each episode allows exactly one answer submission. After the agent
        answers, the episode ends (done=True) and the reward is returned.

        Args:
            action: OfficeQAAction containing the agent's answer string.

        Returns:
            Observation with reward, ground-truth answer, and done=True.
        """
        self._state.step_count += 1

        if self._current_row is None:
            return OfficeQAObservation(
                question="",
                context="",
                source_files=[],
                question_id="",
                difficulty="",
                done=True,
                reward=0.0,
                metadata={"error": "No active episode. Call reset() first."},
            )

        if self._answered:
            return OfficeQAObservation(
                question=self._current_row.get("question", ""),
                context="",
                source_files=[],
                question_id=self._current_row.get("uid", ""),
                difficulty=self._current_row.get("difficulty", ""),
                done=True,
                reward=0.0,
                metadata={"error": "Episode already finished. Call reset() to start a new episode."},
            )

        ground_truth = self._current_row.get("answer", "")

        # Temporarily attach correct_answer to observation for rubric scoring
        obs_for_scoring = OfficeQAObservation(
            question=self._current_row.get("question", ""),
            context="",
            source_files=[],
            question_id=self._current_row.get("uid", ""),
            difficulty=self._current_row.get("difficulty", ""),
            correct_answer=ground_truth,
            done=True,
            reward=0.0,
        )
        reward = self._rubric(action, obs_for_scoring)

        self._answered = True

        logger.info(
            f"[{self._current_row.get('uid')}] predicted={action.answer!r} "
            f"truth={ground_truth!r} reward={reward:.2f}"
        )

        return OfficeQAObservation(
            question=self._current_row.get("question", ""),
            context="",
            source_files=[],
            question_id=self._current_row.get("uid", ""),
            difficulty=self._current_row.get("difficulty", ""),
            correct_answer=ground_truth,
            submitted_answer=action.answer,
            done=True,
            reward=reward,
        )

    @property
    def state(self) -> State:
        return self._state
