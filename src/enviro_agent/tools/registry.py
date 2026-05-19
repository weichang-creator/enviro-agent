"""Tool registry for discovering, validating, and dispatching tool calls."""

import logging
from typing import Any

from enviro_agent.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Container for registered tools with lookup and schema generation.

    Attributes:
        tools: Dict mapping tool name to BaseTool instance.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance.

        Args:
            tool: Tool to register.

        Raises:
            ValueError: If a tool with the same name is already registered.
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool
        logger.debug("Registered tool: %s", tool.name)

    def get(self, name: str) -> BaseTool | None:
        """Get a tool by name.

        Args:
            name: Tool name to look up.

        Returns:
            The BaseTool instance or None if not found.
        """
        return self._tools.get(name)

    def get_schema_list(self) -> list[dict[str, Any]]:
        """Generate OpenAI-compatible tool schemas for all registered tools.

        Returns:
            List of tool schema dicts suitable for the OpenAI tools parameter.
        """
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def list_names(self) -> list[str]:
        """Return the names of all registered tools."""
        return list(self._tools.keys())

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a tool by name with the given arguments.

        Args:
            name: Tool name to execute.
            arguments: Keyword arguments to pass to the tool.

        Returns:
            ToolResult from the tool, or an error result if the tool is not found
            or execution fails.
        """
        tool = self._tools.get(name)
        if tool is None:
            msg = f"Unknown tool: '{name}'. Available: {list(self._tools.keys())}"
            logger.warning(msg)
            return ToolResult(success=False, content="", error=msg)

        try:
            return await tool.execute(**arguments)
        except Exception as exc:
            logger.error("Tool '%s' execution failed: %s", name, exc)
            return ToolResult(success=False, content="", error=str(exc))
