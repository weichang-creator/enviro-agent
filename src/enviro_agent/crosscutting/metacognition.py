"""Metacognition system — LLM-driven error self-repair and result evaluation."""

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.tools.base import ToolResult

logger = logging.getLogger(__name__)


class EvalScore(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"


@dataclass
class EvaluationReport:
    """Output of the metacognitive evaluation step."""

    score: EvalScore
    summary: str
    should_retry: bool = False
    suggestion: str | None = None


@dataclass
class RepairAction:
    """Suggested corrective action after a tool failure."""

    action: str  # 'retry', 'alternative_tool', 'ask_user', 'proceed'
    message: str
    alternative_tool: str | None = None
    modified_args: dict[str, Any] | None = None


EVALUATE_PROMPT = """\
You are a metacognitive monitor for an Environmental Science agent. Evaluate \
the result of a tool execution and decide the next step.

## Tool
Name: {tool_name}
Arguments: {tool_args}

## Result
Success: {success}
Content: {content}
Error: {error}

## Instructions
1. Rate the result: "success" (got what was needed), "partial" (partial info \
but usable), or "failure" (completely wrong/empty/error).
2. Decide if the agent should retry with a different approach.
3. If retrying, suggest a concrete alternative action.

Output ONLY valid JSON with this structure:
```json
{{
    "score": "success|partial|failure",
    "summary": "one-line assessment",
    "should_retry": true/false,
    "suggestion": "what to try differently, or null"
}}
```
"""


class Metacognition:
    """LLM-powered metacognitive monitor that evaluates tool results and
    suggests recovery strategies when tools fail.

    Attributes:
        client: The DeepSeek API client for generating evaluations.
    """

    def __init__(self, client: DeepSeekClient) -> None:
        self._client = client

    def quick_evaluate(self, result: ToolResult) -> EvaluationReport:
        """Fast rule-based evaluation without LLM call. Good for simple cases.

        Args:
            result: The result from a tool execution.

        Returns:
            EvaluationReport with score and recommendation.
        """
        if result.success and result.content:
            return EvaluationReport(
                score=EvalScore.SUCCESS,
                summary="Tool executed successfully.",
            )
        if result.success and not result.content:
            return EvaluationReport(
                score=EvalScore.PARTIAL,
                summary="Tool succeeded but returned empty content.",
                should_retry=False,
                suggestion="Check if the target file or directory is empty.",
            )
        return EvaluationReport(
            score=EvalScore.FAILURE,
            summary=result.error or "Unknown error",
            should_retry=True,
            suggestion="Check the error message and adjust arguments.",
        )

    async def evaluate(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        result: ToolResult,
    ) -> EvaluationReport:
        """Use the LLM to deeply evaluate a tool execution result.

        Args:
            tool_name: Name of the tool that was executed.
            tool_args: Arguments that were passed to the tool.
            result: The result returned by the tool.

        Returns:
            EvaluationReport with a score and actionable recommendation.
        """
        # Fast path for obvious successes
        if result.success and result.content and len(result.content) < 200:
            return self.quick_evaluate(result)

        prompt = EVALUATE_PROMPT.format(
            tool_name=tool_name,
            tool_args=json.dumps(tool_args, ensure_ascii=False),
            success=str(result.success),
            content=result.content[:1000] if result.content else "(empty)",
            error=result.error or "(none)",
        )

        response_parts: list[str] = []
        async for event in self._client.chat_stream(
            [{"role": "user", "content": prompt}],
            model="deepseek-chat",
        ):
            if event["type"] == "token":
                response_parts.append(event["content"])
            elif event["type"] == "error":
                logger.warning("Metacognition evaluation failed: %s", event["message"])
                return self.quick_evaluate(result)

        return self._parse_evaluation("".join(response_parts), result)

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

        # Pattern-based repair suggestions
        error_msg = str(error).lower()
        if "file not found" in error_msg or "no such file" in error_msg:
            return RepairAction(
                action="retry",
                message=f"File not found. Use list_dir to locate the correct path, then retry.",
                alternative_tool="list_dir",
            )
        if "permission" in error_msg or "denied" in error_msg:
            return RepairAction(
                action="alternative_tool",
                message=f"Permission denied for '{tool_name}'. Try a different approach.",
                alternative_tool="read_file",
            )
        if "timeout" in error_msg or isinstance(error, TimeoutError):
            return RepairAction(
                action="retry",
                message=f"Command timed out. Consider breaking into smaller steps.",
            )

        return RepairAction(
            action="ask_user",
            message=f"Tool '{tool_name}' failed: {error}. Manual intervention may be needed.",
        )

    def consolidate(
        self,
        task: str,
        result_success: bool,
        steps_taken: list[str],
    ) -> dict[str, Any]:
        """Extract learnings from a completed task.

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
            "steps": steps_taken[-5:],  # Keep last 5 for reference
            "learnings": [],
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _parse_evaluation(
        self, raw: str, fallback_result: ToolResult
    ) -> EvaluationReport:
        """Parse the LLM's JSON evaluation response."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            idx = cleaned.find("\n")
            cleaned = cleaned[idx + 1 :] if idx != -1 else cleaned[7:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

        try:
            data = json.loads(cleaned)
            return EvaluationReport(
                score=EvalScore(data.get("score", "failure")),
                summary=data.get("summary", ""),
                should_retry=data.get("should_retry", False),
                suggestion=data.get("suggestion"),
            )
        except (json.JSONDecodeError, ValueError):
            logger.debug("Failed to parse metacognition response, using fallback.")
            return self.quick_evaluate(fallback_result)
