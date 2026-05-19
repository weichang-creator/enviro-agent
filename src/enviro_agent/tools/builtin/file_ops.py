"""Built-in file operation tools."""

import os
from pathlib import Path
from typing import Any

from enviro_agent.tools.base import BaseTool, ToolResult


def _resolve_safe(root: str, target: str) -> Path:
    """Resolve and validate that target is within root.

    Args:
        root: The allowed workspace root directory.
        target: The user-provided path to resolve.

    Returns:
        Resolved absolute Path.

    Raises:
        ValueError: If the resolved path escapes the workspace root.
    """
    root_path = Path(root).resolve()
    target_path = (root_path / target).resolve()
    if not str(target_path).startswith(str(root_path)):
        raise ValueError(f"Path traversal detected: {target} escapes workspace.")
    return target_path


class ReadFileTool(BaseTool):
    """Read the contents of a file within the workspace."""

    name = "read_file"
    description = "Read the contents of a file at the given path."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file, relative to workspace root.",
            },
        },
        "required": ["path"],
    }

    def __init__(self, workspace_root: str = ".") -> None:
        self._root = workspace_root

    async def execute(self, path: str, **kwargs: Any) -> ToolResult:
        try:
            file_path = _resolve_safe(self._root, path)
            if not file_path.exists():
                return ToolResult(success=False, content="", error=f"File not found: {path}")
            if file_path.is_dir():
                return ToolResult(success=False, content="", error=f"Path is a directory: {path}")
            content = file_path.read_text(encoding="utf-8")
            return ToolResult(success=True, content=content)
        except (ValueError, OSError) as exc:
            return ToolResult(success=False, content="", error=str(exc))


class WriteFileTool(BaseTool):
    """Write content to a file within the workspace."""

    name = "write_file"
    description = "Write content to a file at the given path, creating parent directories as needed."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file, relative to workspace root.",
            },
            "content": {
                "type": "string",
                "description": "Content to write to the file.",
            },
        },
        "required": ["path", "content"],
    }

    def __init__(self, workspace_root: str = ".") -> None:
        self._root = workspace_root

    async def execute(self, path: str, content: str, **kwargs: Any) -> ToolResult:
        try:
            file_path = _resolve_safe(self._root, path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")
            return ToolResult(
                success=True,
                content=f"Wrote {len(content)} bytes to {path}.",
            )
        except (ValueError, OSError) as exc:
            return ToolResult(success=False, content="", error=str(exc))


class ListDirTool(BaseTool):
    """List the contents of a directory within the workspace."""

    name = "list_dir"
    description = "List files and directories at the given path."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the directory, relative to workspace root. Use '.' for root.",
            },
        },
        "required": ["path"],
    }

    def __init__(self, workspace_root: str = ".") -> None:
        self._root = workspace_root

    async def execute(self, path: str = ".", **kwargs: Any) -> ToolResult:
        try:
            dir_path = _resolve_safe(self._root, path)
            if not dir_path.exists():
                return ToolResult(success=False, content="", error=f"Directory not found: {path}")
            if not dir_path.is_dir():
                return ToolResult(success=False, content="", error=f"Not a directory: {path}")

            entries = []
            for entry in sorted(dir_path.iterdir()):
                kind = "DIR" if entry.is_dir() else "FILE"
                entries.append(f"[{kind}] {entry.name}")
            return ToolResult(success=True, content="\n".join(entries) or "(empty)")
        except (ValueError, OSError) as exc:
            return ToolResult(success=False, content="", error=str(exc))
