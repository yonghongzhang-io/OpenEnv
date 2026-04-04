"""OfficeQA Environment Client.

Connects to a running OfficeQAEnvironment server and provides a
typed interface for RL training loops.

Example (async):
    >>> async with OfficeQAEnv(base_url="http://localhost:8000") as env:
    ...     obs = await env.reset()
    ...     print(obs.question)
    ...     result = await env.step(OfficeQAAction(answer="2,602"))
    ...     print(result.reward)

Example (sync):
    >>> with OfficeQAEnv(base_url="http://localhost:8000").sync() as env:
    ...     obs = env.reset()
    ...     result = env.step(OfficeQAAction(answer="2,602"))
    ...     print(result.reward)
"""

from typing import Dict

from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State
from openenv.core import EnvClient

from .models import OfficeQAAction, OfficeQAObservation


class OfficeQAEnv(EnvClient[OfficeQAAction, OfficeQAObservation]):
    """Client for the OfficeQA RL environment.

    Wraps a running OfficeQAEnvironment server over WebSocket,
    providing typed reset() and step() calls.
    """

    def _step_payload(self, action: OfficeQAAction) -> Dict:
        return {"answer": action.answer}

    def _parse_result(self, payload: Dict) -> StepResult[OfficeQAObservation]:
        obs_data = payload.get("observation", {})
        observation = OfficeQAObservation(
            question=obs_data.get("question", ""),
            context=obs_data.get("context", ""),
            source_files=obs_data.get("source_files", []),
            question_id=obs_data.get("question_id", ""),
            difficulty=obs_data.get("difficulty", ""),
            correct_answer=obs_data.get("correct_answer"),
            submitted_answer=obs_data.get("submitted_answer"),
            done=payload.get("done", False),
            reward=payload.get("reward", 0.0),
            metadata=obs_data.get("metadata", {}),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
