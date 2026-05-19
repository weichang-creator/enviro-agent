"""Tool abstractions — BaseTool ABC and ToolResult."""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class ToolResult(BaseModel):
    """Result returned from tool execution.

    Attributes:
        success: Whether execution completed without error.
        content: The primary output content.
        error: Error message if success is False.
        artifacts: Optional list of artifact metadata (file paths, images, etc.).
    """

    success: bool
    content: str
    error: str | None = None
    artifacts: list[dict[str, Any]] | None = None


class BaseTool(ABC):
    """Abstract base class for all agent tools.

    Attributes:
        name: Unique tool identifier (used in OpenAI function-calling schemas).
        description: Human-readable description of what the tool does.
        parameters: JSON Schema dict describing the tool's input parameters.
    """

    name: str
    description: str
    parameters: dict[str, Any]

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given keyword arguments.

        Args:
            **kwargs: Arguments matching the tool's parameters schema.

        Returns:
            ToolResult indicating success or failure.
        """
        ...

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert this tool to an OpenAI-compatible function-calling schema.

        Returns:
            Dict with 'type' and 'function' keys in OpenAI tool format.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
