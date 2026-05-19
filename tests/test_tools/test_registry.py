"""Tests for ToolRegistry."""

import pytest

from enviro_agent.tools.base import BaseTool, ToolResult
from enviro_agent.tools.registry import ToolRegistry
from enviro_agent.tools.builtin.file_ops import ReadFileTool
from enviro_agent.tools.builtin.bash_exec import BashTool


class TestToolRegistry:
    def test_registers_tool(self):
        registry = ToolRegistry()
        tool = ReadFileTool(workspace_root=".")
        registry.register(tool)
        assert registry.get("read_file") is tool

    def test_rejects_duplicate_name(self):
        registry = ToolRegistry()
        tool = ReadFileTool(workspace_root=".")
        registry.register(tool)
        with pytest.raises(ValueError, match="already registered"):
            registry.register(ReadFileTool(workspace_root="."))

    def test_get_unknown_returns_none(self):
        registry = ToolRegistry()
        assert registry.get("nonexistent") is None

    def test_schema_list_includes_registered(self):
        registry = ToolRegistry()
        tool = ReadFileTool(workspace_root=".")
        registry.register(tool)
        schemas = registry.get_schema_list()
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "read_file"

    def test_list_names(self):
        registry = ToolRegistry()
        registry.register(ReadFileTool(workspace_root="."))
        registry.register(BashTool(workspace_root="."))
        names = registry.list_names()
        assert "read_file" in names
        assert "bash" in names

    async def test_execute_dispatches_correctly(self, temp_workspace):
        import os
        path = os.path.join(temp_workspace, "hello.txt")
        with open(path, "w") as f:
            f.write("data")

        registry = ToolRegistry()
        registry.register(ReadFileTool(workspace_root=temp_workspace))
        result = await registry.execute("read_file", {"path": "hello.txt"})
        assert result.success
        assert result.content == "data"

    async def test_execute_unknown_tool_returns_error(self):
        registry = ToolRegistry()
        result = await registry.execute("no_such_tool", {})
        assert not result.success
        assert "Unknown tool" in result.error
