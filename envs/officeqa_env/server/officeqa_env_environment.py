"""OfficeQA Environment Implementation.

An RL environment that presents U.S. Treasury Bulletin Q&A tasks.
The agent receives a question + retrieved document context as observation,
submits an answer, and receives a reward based on multi-tier scoring.

Dataset: 790 questions drawn from the OfficeQA benchmark.
Documents: 697 U.S. Treasury Bulletin files (1939-2025).

Reward tiers (ExactMatchRubric):
  1.0  — exact string match after normalization
  0.8  — numeric value within 1% (with unit scaling)
  0.6  — token F1 ≥ 0.7 (strong partial overlap)
  0.3  — token F1 ≥ 0.4 (weak partial overlap)
  0.0  — no significant overlap

MCP Tools (available in production mode):
  get_question()                 — return the current question + context
  search_context(query)          — search for additional relevant context
  submit_answer(answer)          — evaluate an answer and return reward

Episode lifecycle:
  reset()  → sample a question, retrieve context, return observation
  step()   → accept OfficeQAAction, score answer, set done=True
  The episode ends after one step. Call reset() to start a new episode.
"""

from __future__ import annotations

import csv
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING
from uuid import uuid4

from fastmcp import FastMCP

from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.types import State

# Support both package-relative imports (Docker) and local dev imports
try:
    from models import OfficeQAAction, OfficeQAObservation
    from retrieval import retrieve_context
    from rubric import ExactMatchRubric
except ImportError:
    from officeqa_env.models import OfficeQAAction, OfficeQAObservation
    from officeqa_env.server.retrieval import retrieve_context
    from officeqa_env.server.rubric import ExactMatchRubric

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


class OfficeQAEnvironment(MCPEnvironment):
    """RL environment for U.S. Treasury Bulletin question answering.

    Each episode presents one question. The agent retrieves context and
    submits an answer to receive a reward. Episodes are single-step.

    Supports two interaction modes:
    - Standard (WebSocket step API): send OfficeQAAction with answer field.
    - MCP (tool calling): use get_question(), search_context(), submit_answer().

    Example (direct server-side):
        >>> env = OfficeQAEnvironment()
        >>> obs = env.reset()
        >>> print(obs.question)
        >>> result = env.step(OfficeQAAction(answer="2,602"))
        >>> print(result.reward)  # 1.0 if correct
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._rubric = ExactMatchRubric()
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._dataset = _load_dataset(DATASET_PATH)
        self._current_row: dict | None = None
        self._current_context: str = ""
        self._current_source_files: list[str] = []
        self._answered = False

        if not self._dataset:
            logger.warning("Dataset is empty — environment will return empty observations.")

        # --- MCP Tools ---
        mcp = FastMCP("officeqa_env")

        @mcp.tool
        def get_question() -> dict:
            """Get the current question and retrieved context.

            Returns the question text, retrieved Treasury Bulletin snippets,
            source file names, question ID, and difficulty level.

            Call this after reset() to retrieve the question details before
            submitting an answer.

            Returns:
                dict with: question, context, source_files, question_id,
                difficulty. Returns an error dict if no episode is active.
            """
            if self._current_row is None:
                return {"error": "No active episode. Call reset() first."}
            return {
                "question": self._current_row.get("question", ""),
                "context": self._current_context,
                "source_files": self._current_source_files,
                "question_id": self._current_row.get("uid", ""),
                "difficulty": self._current_row.get("difficulty", ""),
            }

        @mcp.tool
        def search_context(query: str) -> dict:
            """Search for additional relevant context from Treasury Bulletins.

            Use this to find supplementary document passages beyond what
            was retrieved automatically on reset(). Useful when the initial
            context is insufficient to answer the question.

            Args:
                query: Search query string (keywords or question paraphrase).

            Returns:
                dict with: context (additional snippets), source_files.
            """
            if self._current_row is None:
                return {"error": "No active episode. Call reset() first."}
            ctx, sources = retrieve_context(query, hint_files=None)
            return {
                "context": ctx,
                "source_files": sources,
            }

        @mcp.tool
        def submit_answer(answer: str) -> dict:
            """Submit an answer to the current question and receive a reward.

            This terminates the current episode. Call reset() to start a new
            episode after submitting.

            Args:
                answer: The agent's answer (number, date, or short phrase).
                        Examples: "2,602", "42.5 billion", "March 1942"

            Returns:
                dict with: reward (0.0–1.0), correct_answer, submitted_answer,
                scoring_tier (which tier matched), done (always True).
                Returns an error dict if no episode is active or already submitted.
            """
            if self._current_row is None:
                return {"error": "No active episode. Call reset() first."}
            if self._answered:
                return {"error": "Episode already finished. Call reset() for a new episode."}

            ground_truth = self._current_row.get("answer", "")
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
            action_for_scoring = OfficeQAAction(answer=answer)
            reward = self._rubric(action_for_scoring, obs_for_scoring)
            self._answered = True
            self._state.step_count += 1

            # Determine scoring tier label for observability
            if reward >= 1.0:
                tier = "exact_match"
            elif reward >= 0.8:
                tier = "numeric_near_match"
            elif reward >= 0.6:
                tier = "f1_strong"
            elif reward >= 0.3:
                tier = "f1_weak"
            else:
                tier = "no_match"

            logger.info(
                f"[{self._current_row.get('uid')}] MCP answer={answer!r} "
                f"truth={ground_truth!r} reward={reward:.2f} tier={tier}"
            )
            return {
                "reward": reward,
                "correct_answer": ground_truth,
                "submitted_answer": answer,
                "scoring_tier": tier,
                "done": True,
            }

        super().__init__(mcp)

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
                        Falls back to the full pool if no questions match.

        Returns:
            Observation containing the question and retrieved context.
        """
        if seed is not None:
            random.seed(seed)

        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        self._answered = False

        pool = self._dataset
        if difficulty:
            filtered = [r for r in pool if r.get("difficulty", "").lower() == difficulty.lower()]
            pool = filtered if filtered else self._dataset

        self._current_row = random.choice(pool) if pool else None

        if self._current_row is None:
            self._current_context = ""
            self._current_source_files = []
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
        hint_files = (
            [f.strip() for f in hint_files_raw.split(",") if f.strip()]
            if hint_files_raw
            else []
        )

        context, source_names = retrieve_context(question, hint_files=hint_files)
        self._current_context = context
        self._current_source_files = source_names

        return OfficeQAObservation(
            question=question,
            context=context,
            source_files=source_names,
            question_id=self._current_row.get("uid", ""),
            difficulty=self._current_row.get("difficulty", ""),
            done=False,
            reward=0.0,
        )

    def _step_impl(
        self,
        action: OfficeQAAction,  # type: ignore[override]
        **kwargs: Any,
    ) -> OfficeQAObservation:
        """Evaluate the agent's answer (called by MCPEnvironment.step()).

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
            f"[{self._current_row.get('uid')}] step answer={action.answer!r} "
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
