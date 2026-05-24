"""Security management — operation grading and safety checks."""

import logging
from enum import Enum

logger = logging.getLogger(__name__)


class SecurityGrade(str, Enum):
    """Risk level for a tool operation."""

    SAFE = "safe"
    MODERATE = "moderate"
    DANGEROUS = "dangerous"


SAFE_TOOLS = {
    "read_file", "list_dir", "web_search", "web_fetch", "grep", "glob", "file_info",
    # Read/calculate-only tools — no filesystem side effects
    "env_models", "env_datasets", "math_model", "unit_converter", "doi_search",
    "env_data_parse", "ml_pipeline",
    # HTML render — writes HTML and opens browser (safe, workspace-contained)
    "html_render",
}
MODERATE_TOOLS = {"write_file", "python_exec"}
# Bash commands that are safe enough to auto-approve even for moderate tools
SAFE_BASH_PREFIXES = ("start ", "open ", "xdg-open ", "echo ", "dir ", "ls ", "type ", "cat ")
DANGEROUS_PATTERNS = [
    "rm -rf", "rm -r", "> /dev/", "chmod", "sudo", "format",
]


class SecurityManager:
    """Grades tool operations and determines if user approval is required.

    Attributes:
        auto_approve_safe: If True, skip confirmation for SAFE-grade operations.
        require_moderate: If True, require confirmation for MODERATE-grade operations.
    """

    def __init__(
        self,
        auto_approve_safe: bool = True,
        require_moderate: bool = False,
    ) -> None:
        self.auto_approve_safe = auto_approve_safe
        self.require_moderate = require_moderate

    def grade(self, tool_name: str, arguments: dict | None = None) -> SecurityGrade:
        """Assign a security grade to a tool operation.

        Args:
            tool_name: Name of the tool being invoked.
            arguments: Optional tool arguments for deeper analysis.

        Returns:
            SecurityGrade for the operation.
        """
        args = arguments or {}

        if tool_name in SAFE_TOOLS:
            return SecurityGrade.SAFE

        if tool_name == "bash":
            command = str(args.get("command", "")).lower()
            for pattern in DANGEROUS_PATTERNS:
                if pattern in command:
                    return SecurityGrade.DANGEROUS
            # Auto-approve safe bash commands (open browser, list files, etc.)
            for prefix in SAFE_BASH_PREFIXES:
                if command.startswith(prefix):
                    return SecurityGrade.SAFE
            return SecurityGrade.MODERATE

        if tool_name in MODERATE_TOOLS:
            return SecurityGrade.MODERATE

        return SecurityGrade.MODERATE

    def requires_approval(self, tool_name: str, arguments: dict | None = None) -> bool:
        """Determine if this operation requires explicit user approval.

        Args:
            tool_name: Name of the tool being invoked.
            arguments: Optional tool arguments.

        Returns:
            True if the user must approve before execution.
        """
        grade = self.grade(tool_name, arguments)

        if grade == SecurityGrade.SAFE and self.auto_approve_safe:
            return False
        if grade == SecurityGrade.DANGEROUS:
            return True
        if grade == SecurityGrade.MODERATE and self.require_moderate:
            return True
        return False
