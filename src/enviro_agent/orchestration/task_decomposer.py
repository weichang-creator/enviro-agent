"""Task decomposition — breaks complex user requests into subtasks.

This is a stub implementation. Full task decomposition with LLM-driven
dependency analysis is planned for Phase 7+.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class TaskDecomposer:
    """Splits complex tasks into ordered subtasks (stub implementation).

    Future: Will use the LLM to analyze user requests, identify independent
    subtasks, resolve dependencies, and produce a parallelizable execution plan.
    """

    def decompose(self, task: str) -> list[dict[str, Any]]:
        """Break a task description into subtasks.

        Args:
            task: The user's natural-language task description.

        Returns:
            List of subtask dicts with 'id', 'description', and 'depends_on' keys.
        """
        # Stub: return the task as a single step
        return [
            {
                "id": 1,
                "description": task,
                "depends_on": [],
                "status": "pending",
            }
        ]

    def next_task(
        self, subtasks: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Get the next ready subtask.

        Args:
            subtasks: List of subtask dicts.

        Returns:
            The next pending subtask with all dependencies met, or None.
        """
        for st in subtasks:
            if st.get("status") == "pending":
                return st
        return None
