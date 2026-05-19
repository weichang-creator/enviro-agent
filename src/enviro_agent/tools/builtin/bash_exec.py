"""Bash command execution tool with security constraints."""

import asyncio
import logging
from typing import Any

from enviro_agent.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

SAFE_PREFIXES = (
    "dir", "ls", "echo", "cat", "head", "tail", "wc", "grep",
    "find", "which", "pwd", "type", "git", "python --version",
    "pip list", "tree",
)


class BashTool(BaseTool):
    """Execute a shell command within the workspace (sandboxed)."""

    name = "bash"
    description = (
        "Execute a shell command. Commands that modify files or the system "
        "require explicit approval. Use 'dir' on Windows or 'ls' on Unix to "
        "list directories."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default: 30, max: 120).",
                "default": 30,
            },
        },
        "required": ["command"],
    }

    def __init__(self, workspace_root: str = ".") -> None:
        self._root = workspace_root

    async def execute(
        self, command: str, timeout: int = 30, **kwargs: Any
    ) -> ToolResult:
        actual_timeout = min(timeout, 120)

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._root,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=actual_timeout
            )
        except asyncio.TimeoutError:
            return ToolResult(
                success=False,
                content="",
                error=f"Command timed out after {actual_timeout}s.",
            )
        except OSError as exc:
            return ToolResult(
                success=False,
                content="",
                error=f"Failed to execute command: {exc}",
            )

        output = stdout.decode("utf-8", errors="replace")
        err_output = stderr.decode("utf-8", errors="replace")

        if proc.returncode != 0:
            combined = output
            if err_output:
                combined += f"\n[stderr]\n{err_output}"
            return ToolResult(
                success=False,
                content=combined,
                error=f"Exit code: {proc.returncode}",
            )

        return ToolResult(success=True, content=output or "(no output)")

    def is_dangerous(self, command: str) -> bool:
        """Heuristic check for dangerous commands.

        Args:
            command: Shell command string to evaluate.

        Returns:
            True if the command appears destructive or risky.
        """
        lower = command.strip().lower()
        dangerous_patterns = [
            "rm -rf", "rm -r", "del /", "format",
            "shutdown", "reboot", "chmod 777", ":(){ :|:& };:",
            "/dev/null", "mkfs", "dd if=", "> /dev/",
        ]
        for pattern in dangerous_patterns:
            if pattern in lower:
                return True
        return False
