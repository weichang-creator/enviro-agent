"""Audit logging for agent operations."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class AuditLogger:
    """Writes structured JSON audit entries to a log file.

    Attributes:
        log_path: File path for the audit log.
    """

    def __init__(self, log_path: str = ".enviro_agent/audit.log") -> None:
        self._path = Path(log_path)

    def _ensure_dir(self) -> None:
        """Create the audit log directory if it doesn't exist."""
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        event: str,
        session_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Append an audit entry to the log.

        Args:
            event: Event name (e.g. 'tool_call', 'session_start', 'error').
            session_id: Session identifier.
            details: Optional extra context dict.
        """
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "session_id": session_id,
            "details": details or {},
        }
        try:
            self._ensure_dir()
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("Failed to write audit log: %s", exc)
