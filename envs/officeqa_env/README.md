---
title: OfficeQA Environment Server
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - qa
  - treasury
  - rl
---

# OfficeQA Environment

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) RL environment that
benchmarks LLM agents on question answering over U.S. Treasury Bulletin
documents.

The agent receives a question and retrieved document snippets as its
observation, then submits a single answer to receive a reward.

**Dataset**: 790 questions drawn from the OfficeQA benchmark.  
**Documents**: 697 U.S. Treasury Bulletin files (1939–2025).

---

## Scoring

| Reward | Condition |
|--------|-----------|
| `1.0`  | Exact string match after normalization |
| `0.8`  | Numeric value within 1% (after unit scaling — "2.6 billion" ≈ "2,600,000,000") |
| `0.6`  | Token-level F1 ≥ 0.7 (strong partial overlap) |
| `0.3`  | Token-level F1 ≥ 0.4 (weak partial overlap) |
| `0.0`  | No significant overlap |

---

## Quick Start

```python
import asyncio
from officeqa_env import OfficeQAAction, OfficeQAEnv

async def run():
    async with OfficeQAEnv(base_url="http://localhost:8000") as env:
        # Reset: receive a question + retrieved context
        result = await env.reset()
        obs = result.observation
        print(f"[{obs.question_id}] ({obs.difficulty}) {obs.question}")
        print(f"\nContext:\n{obs.context[:500]}...")

        # Step: submit an answer
        result = await env.step(OfficeQAAction(answer="2,602"))
        print(f"\nReward:  {result.reward}")
        print(f"Correct: {result.observation.correct_answer}")
        print(f"Yours:   {result.observation.submitted_answer}")

asyncio.run(run())
```

**Synchronous** (via `.sync()` wrapper):

```python
from officeqa_env import OfficeQAAction, OfficeQAEnv

with OfficeQAEnv(base_url="http://localhost:8000").sync() as env:
    result = env.reset()
    obs = result.observation

    print(f"Question: {obs.question}")
    print(f"Difficulty: {obs.difficulty}")
    print(f"Source files: {obs.source_files}")

    result = env.step(OfficeQAAction(answer="42.5 billion"))
    print(f"Reward: {result.reward}")
```

---

## Action & Observation

### `OfficeQAAction`

| Field    | Type  | Description                              |
|----------|-------|------------------------------------------|
| `answer` | `str` | The agent's answer to the current question |

### `OfficeQAObservation`

| Field            | Type            | When populated   | Description |
|------------------|-----------------|------------------|-------------|
| `question`       | `str`           | reset + step     | The question to answer |
| `context`        | `str`           | reset only       | Retrieved Treasury Bulletin snippets |
| `source_files`   | `List[str]`     | reset only       | Source filenames used for retrieval |
| `question_id`    | `str`           | reset + step     | Unique question ID (e.g. `UID0001`) |
| `difficulty`     | `str`           | reset + step     | `"easy"` / `"medium"` / `"hard"` |
| `correct_answer` | `Optional[str]` | step only        | Ground-truth answer (revealed after submission) |
| `submitted_answer`| `Optional[str]`| step only        | The answer the agent submitted |
| `reward`         | `float`         | step only        | Score for this episode (0.0–1.0) |
| `done`           | `bool`          | always           | `True` after step (single-step episodes) |

---

## Running the Server

```bash
# From the officeqa_env directory
uvicorn server.app:app --port 8000

# Or with Docker
docker build -t officeqa-env:latest -f server/Dockerfile .
docker run -p 8000:8000 officeqa-env:latest
```

**Environment variables** (all optional):

| Variable              | Default                              | Description |
|-----------------------|--------------------------------------|-------------|
| `OFFICEQA_DATASET`    | `data/officeqa.csv`                  | Path to the QA CSV file |
| `TREASURY_DATA_DIR`   | `treasury_data/`                     | Directory of `.txt` bulletin files |
| `SOURCE_MAX_CHARS`    | `8000`                               | Max chars per retrieved snippet |
| `MAX_SOURCE_FILES`    | `2`                                  | Max source files to retrieve |

---

## Filtering by Difficulty

You can pin episodes to a specific difficulty level:

```python
async with OfficeQAEnv(base_url="http://localhost:8000") as env:
    # Only sample hard questions
    result = await env.reset(difficulty="hard")
    obs = result.observation
    assert obs.difficulty == "hard"
```

Supported values: `"easy"`, `"medium"`, `"hard"` (case-insensitive).

---

## GRPO Training Integration

```python
import asyncio
from officeqa_env import OfficeQAAction, OfficeQAEnv

async def rollout(env_url: str, llm_fn, n_episodes: int = 100):
    """Collect (prompt, answer, reward) tuples for GRPO."""
    results = []
    async with OfficeQAEnv(base_url=env_url) as env:
        for _ in range(n_episodes):
            result = await env.reset()
            obs = result.observation

            # Build prompt for the LLM
            prompt = (
                f"Answer the following question based on the provided context.\n\n"
                f"Question: {obs.question}\n\n"
                f"Context:\n{obs.context}\n\n"
                f"Answer concisely (number, date, or short phrase):"
            )

            # Generate answer with your LLM
            answer = await llm_fn(prompt)

            # Submit and collect reward
            result = await env.step(OfficeQAAction(answer=answer))
            results.append({
                "prompt": prompt,
                "answer": answer,
                "reward": result.reward,
                "correct": result.observation.correct_answer,
                "difficulty": obs.difficulty,
            })

    return results
```

---

## Concurrent Sessions (for parallel GRPO rollouts)

Multiple agents can run simultaneously — each WebSocket connection gets its
own isolated environment session:

```python
import asyncio
from officeqa_env import OfficeQAAction, OfficeQAEnv

async def single_episode(env_url: str, agent_id: int) -> float:
    async with OfficeQAEnv(base_url=env_url) as env:
        result = await env.reset()
        answer = f"placeholder-{agent_id}"          # replace with real LLM call
        result = await env.step(OfficeQAAction(answer=answer))
        return result.reward

async def parallel_rollouts(env_url: str, n: int = 8):
    tasks = [single_episode(env_url, i) for i in range(n)]
    rewards = await asyncio.gather(*tasks)
    print(f"Mean reward: {sum(rewards) / len(rewards):.3f}")

asyncio.run(parallel_rollouts("http://localhost:8000", n=8))
```

> **Note**: The server is configured with `max_concurrent_envs=8`.  
> Increase this value in `server/app.py` to support more parallel sessions.

---

## Deploying to Hugging Face Spaces

```bash
# From the officeqa_env directory
openenv push

# Or specify a target
openenv push --repo-id my-org/officeqa-env --private
```

After deployment the space exposes:
- **`/web`** — Interactive UI for human exploration
- **`/docs`** — OpenAPI / Swagger documentation
- **`/health`** — Health check endpoint
- **`/ws`** — WebSocket endpoint for persistent sessions

---

## Project Structure

```
officeqa_env/
├── __init__.py            # Module exports: OfficeQAAction, OfficeQAObservation, OfficeQAEnv
├── README.md              # This file
├── openenv.yaml           # OpenEnv manifest
├── pyproject.toml         # Project dependencies
├── client.py              # OfficeQAEnv client (EnvClient subclass)
├── models.py              # Action and Observation model definitions
├── data/
│   └── officeqa.csv       # 790-question QA dataset
├── treasury_data/         # 697 U.S. Treasury Bulletin .txt files
└── server/
    ├── __init__.py        # Server module exports
    ├── officeqa_env_environment.py  # Core environment logic
    ├── retrieval.py       # Document retrieval and snippet extraction
    ├── rubric.py          # Reward computation (exact match + F1 partial credit)
    ├── app.py             # FastAPI application (HTTP + WebSocket)
    └── Dockerfile         # Container image definition
```
