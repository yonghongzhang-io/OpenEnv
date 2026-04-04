"""Data models for the OfficeQA Environment.

The OfficeQA environment presents U.S. Treasury Bulletin questions to an agent
and evaluates the agent's answers using exact-match scoring.
"""

from typing import List, Optional

from pydantic import Field

from openenv.core.env_server.types import Action, Observation


class OfficeQAAction(Action):
    """Action: the agent submits an answer to the current question."""

    answer: str = Field(..., description="The agent's answer to the current question")


class OfficeQAObservation(Observation):
    """Observation returned after reset() or step().

    On reset(): contains the question and retrieved context snippets.
    On step(): additionally contains scoring feedback.
    """

    question: str = Field(default="", description="The current question to answer")
    context: str = Field(default="", description="Retrieved Treasury document snippets relevant to the question")
    source_files: List[str] = Field(default_factory=list, description="Source Treasury Bulletin files used")
    question_id: str = Field(default="", description="Unique question identifier (e.g. UID0001)")
    difficulty: str = Field(default="", description="Question difficulty: easy, medium, or hard")
    correct_answer: Optional[str] = Field(default=None, description="Ground-truth answer (revealed after step)")
    submitted_answer: Optional[str] = Field(default=None, description="The answer the agent submitted")
