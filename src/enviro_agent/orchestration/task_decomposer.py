"""Task decomposition — breaks complex user requests into subtasks via LLM."""

import json
import logging
from typing import Any

from enviro_agent.cognition.client import DeepSeekClient

logger = logging.getLogger(__name__)

DECOMPOSE_PROMPT = """\
You are a task planner for an Environmental Science agent. The user has \
submitted the following request:

<USER_REQUEST>
{task}
</USER_REQUEST>

Break this request into a sequence of subtasks. Each subtask should be \
an atomic step the agent can complete using tools (file operations, bash, \
code execution, web search).

Rules:
- If the request is simple (one clear action), return a single subtask.
- If complex, break into 2-5 subtasks with clear dependencies.
- Each subtask must have a concise, actionable description.
- Use "depends_on" to indicate which subtask IDs must complete first.

Output ONLY valid JSON in this exact format:
```json
[
  {{
    "id": 1,
    "description": "Read the air quality dataset and inspect its columns",
    "depends_on": [],
    "status": "pending"
  }}
]
```
"""


class TaskDecomposer:
    """Splits complex user requests into ordered subtasks using the LLM.

    Attributes:
        client: The DeepSeek API client for generating decomposition plans.
    """

    def __init__(self, client: DeepSeekClient) -> None:
        self._client = client

    async def decompose(self, task: str) -> list[dict[str, Any]]:
        """Break a task description into subtasks via LLM.

        Args:
            task: The user's natural-language task description.

        Returns:
            List of subtask dicts with 'id', 'description', 'depends_on',
            and 'status' keys.
        """
        prompt = DECOMPOSE_PROMPT.format(task=task)
        response_parts: list[str] = []

        async for event in self._client.chat_stream(
            [{"role": "user", "content": prompt}],
            model="deepseek-chat",
        ):
            if event["type"] == "token":
                response_parts.append(event["content"])
            elif event["type"] == "error":
                logger.warning("Task decomposition failed: %s", event["message"])
                return self._fallback(task)

        raw = "".join(response_parts)
        return self._parse_response(raw, task)

    def next_task(
        self, subtasks: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Get the next ready subtask — pending with all dependencies met.

        Args:
            subtasks: List of subtask dicts.

        Returns:
            The next pending subtask ready to execute, or None.
        """
        completed_ids = {
            st["id"] for st in subtasks if st.get("status") == "completed"
        }
        for st in subtasks:
            if st.get("status") != "pending":
                continue
            deps = st.get("depends_on", [])
            if all(d in completed_ids for d in deps):
                return st
        return None

    @staticmethod
    def progress(subtasks: list[dict[str, Any]]) -> str:
        """Return a progress summary string."""
        total = len(subtasks)
        done = sum(1 for s in subtasks if s.get("status") == "completed")
        return f"Subtask {done}/{total}"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_response(
        self, raw: str, original_task: str
    ) -> list[dict[str, Any]]:
        """Extract JSON subtask array from the LLM response."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            # Remove opening fence (```json or ```)
            idx = cleaned.find("\n")
            cleaned = cleaned[idx + 1 :] if idx != -1 else cleaned[7:]
            # Remove closing fence
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

        try:
            result = json.loads(cleaned)
            if isinstance(result, list):
                return self._normalize(result)
        except json.JSONDecodeError:
            # Try to find JSON array inside the text
            for start_char, end_char in [("[", "]"), ("[", "\n]")]:
                start = raw.find(start_char)
                end = raw.rfind(end_char)
                if start != -1 and end != -1 and end > start:
                    try:
                        result = json.loads(raw[start : end + 1])
                        if isinstance(result, list):
                            return self._normalize(result)
                    except json.JSONDecodeError:
                        continue

        logger.warning("Failed to parse LLM decomposition, using fallback.")
        return self._fallback(original_task)

    @staticmethod
    def _normalize(subtasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure each subtask has the required keys."""
        for i, st in enumerate(subtasks):
            st.setdefault("id", i + 1)
            st.setdefault("description", str(st.get("description", "")))
            st.setdefault("depends_on", [])
            st.setdefault("status", "pending")
        return subtasks

    @staticmethod
    def _fallback(task: str) -> list[dict[str, Any]]:
        """Return the task as a single subtask when decomposition fails."""
        return [
            {
                "id": 1,
                "description": task,
                "depends_on": [],
                "status": "pending",
            }
        ]
