"""Tests for built-in file operation tools."""

import pytest

from enviro_agent.tools.builtin.file_ops import (
    ReadFileTool,
    WriteFileTool,
    ListDirTool,
)


class TestReadFileTool:
    async def test_reads_existing_file(self, temp_workspace):
        import os
        path = os.path.join(temp_workspace, "test.txt")
        with open(path, "w") as f:
            f.write("hello world")

        tool = ReadFileTool(workspace_root=temp_workspace)
        result = await tool.execute(path="test.txt")
        assert result.success
        assert result.content == "hello world"

    async def test_returns_error_for_missing_file(self, temp_workspace):
        tool = ReadFileTool(workspace_root=temp_workspace)
        result = await tool.execute(path="nonexistent.txt")
        assert not result.success
        assert "not found" in result.error

    async def test_prevents_path_traversal(self, temp_workspace):
        tool = ReadFileTool(workspace_root=temp_workspace)
        result = await tool.execute(path="../etc/passwd")
        assert not result.success
        assert "traversal" in result.error.lower()


class TestWriteFileTool:
    async def test_writes_and_creates_dirs(self, temp_workspace):
        import os
        tool = WriteFileTool(workspace_root=temp_workspace)
        result = await tool.execute(path="subdir/file.txt", content="hello")
        assert result.success
        written = os.path.join(temp_workspace, "subdir", "file.txt")
        with open(written) as f:
            assert f.read() == "hello"

    async def test_prevents_path_traversal(self, temp_workspace):
        tool = WriteFileTool(workspace_root=temp_workspace)
        result = await tool.execute(path="../evil.sh", content="bad")
        assert not result.success


class TestListDirTool:
    async def test_lists_files_and_dirs(self, temp_workspace):
        import os
        os.makedirs(os.path.join(temp_workspace, "subdir"))
        with open(os.path.join(temp_workspace, "a.txt"), "w") as f:
            f.write("a")

        tool = ListDirTool(workspace_root=temp_workspace)
        result = await tool.execute(path=".")
        assert result.success
        assert "[DIR] subdir" in result.content
        assert "[FILE] a.txt" in result.content

    async def test_prevents_path_traversal(self, temp_workspace):
        tool = ListDirTool(workspace_root=temp_workspace)
        result = await tool.execute(path="../other")
        assert not result.success
