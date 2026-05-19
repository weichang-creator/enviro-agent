"""Metacognition system — error self-repair, result self-evaluation, skill consolidation.

This is a stub implementation. Full metacognition (error pattern learning,
automatic recovery strategies, skill consolidation) is planned for Phase 7+.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from enviro_agent.tools.base import ToolResult

logger = logging.getLogger(__name__)


class EvalScore(str, Enum):
    """Qualitative rating for a tool execution result."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"


@dataclass
class EvaluationReport:
    """Output of the metacognitive evaluation step.

    Attributes:
        score: Qualitative result rating.
        summary: One-line assessment of the tool result.
        should_retry: Whether the agent should attempt a different approach.
        suggestion: Suggested next action if the result was unsatisfactory.
    """

    score: EvalScore
    summary: str
    should_retry: bool = False
    suggestion: str | None = None


@dataclass
class RepairAction:
    """Suggested corrective action after a tool failure.

    Attributes:
        action: Type of repair (e.g. 'retry', 'alternative_tool', 'ask_user').
        message: Explanation for the orchestrator.
        alternative_tool: Name of an alternative tool to try, if any.
        modified_args: Adjusted arguments for a retry, if any.
    """

    action: str
    message: str
    alternative_tool: str | None = None
    modified_args: dict[str, Any] | None = None


class Metacognition:
    """Stub metacognition layer. Currently passes results through unchanged.

    Future: Will use the LLM to evaluate results, learn error patterns,
    and suggest recovery strategies automatically.
    """

    def evaluate(self, result: ToolResult) -> EvaluationReport:
        """Evaluate the quality of a tool execution result.

        Args:
            result: The result from a tool execution.

        Returns:
            EvaluationReport with score and recommendation.
        """
        if result.success:
            return EvaluationReport(
                score=EvalScore.SUCCESS,
                summary="Tool executed successfully.",
            )
        return EvaluationReport(
            score=EvalScore.FAILURE,
            summary=result.error or "Unknown error",
            should_retry=False,
            suggestion="Check the error and adjust arguments before retrying.",
        )

    def repair(self, error: Exception, tool_name: str) -> RepairAction:
        """Suggest a repair strategy for a tool execution exception.

        Args:
            error: The exception that occurred.
            tool_name: Name of the tool that failed.

        Returns:
            RepairAction with recommended next step.
        """
        logger.warning(
            "Tool '%s' raised %s: %s", tool_name, type(error).__name__, error
        )
        return RepairAction(
            action="ask_user",
            message=f"Tool '{tool_name}' failed: {error}. Manual intervention needed.",
        )

    def consolidate(
        self,
        task: str,
        result_success: bool,
        steps_taken: list[str],
    ) -> dict[str, Any]:
        """Extract learnings from a completed task (stub).

        Args:
            task: The original task description.
            result_success: Whether the task completed successfully.
            steps_taken: List of steps the agent took.

        Returns:
            Dict with structured learnings for future reference.
        """
        return {
            "task": task,
            "success": result_success,
            "steps_count": len(steps_taken),
            "learnings": [],
        }
