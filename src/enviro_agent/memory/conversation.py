"""Conversation memory with sliding window and optional disk persistence."""

import json
import logging
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from enviro_agent.memory.base import BaseMemory, MemoryEntry

logger = logging.getLogger(__name__)


class ConversationMemory(BaseMemory):
    """Sliding-window conversation memory with optional disk persistence.

    Attributes:
        window_size: Maximum number of conversation turns to retain.
        persistence_path: If set, save/load history from this JSON file.
    """

    def __init__(
        self,
        window_size: int = 20,
        persistence_path: str | None = None,
    ) -> None:
        super().__init__()
        self._persistence_path = persistence_path
        self._history: deque[dict[str, Any]] = deque(maxlen=window_size)
        self._entries: dict[str, MemoryEntry] = {}
        # Load previous conversation if available
        self._load_from_disk()

    # ------------------------------------------------------------------
    # Disk persistence
    # ------------------------------------------------------------------

    def _load_from_disk(self) -> None:
        """Restore conversation history from disk."""
        if not self._persistence_path:
            return
        try:
            with open(self._persistence_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            messages = data.get("messages", [])
            for msg in messages[-self._history.maxlen:]:
                self._history.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", ""),
                })
            if messages:
                logger.info("Loaded %d messages from %s", len(messages), self._persistence_path)
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def _save_to_disk(self) -> None:
        """Persist conversation history to disk."""
        if not self._persistence_path:
            return
        os.makedirs(os.path.dirname(self._persistence_path) or ".", exist_ok=True)
        try:
            data = {
                "messages": list(self._history),
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
            with open(self._persistence_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except OSError as exc:
            logger.warning("Failed to save conversation: %s", exc)

    # ------------------------------------------------------------------
    # Message API
    # ------------------------------------------------------------------

    async def add_message(self, role: str, content: str) -> None:
        """Add a single message to the conversation history.

        Args:
            role: Message role (user, assistant, system, tool).
            content: Message content.
        """
        self._history.append({"role": role, "content": content})
        self._save_to_disk()

    def get_history(self) -> list[dict[str, Any]]:
        """Return the full conversation history.

        Returns:
            List of message dicts ordered oldest-first.
        """
        return list(self._history)

    async def add_messages(self, messages: list[dict[str, Any]]) -> None:
        """Bulk-add messages to the history.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
        """
        for msg in messages:
            self._history.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", ""),
            })
        self._save_to_disk()

    # ---- BaseMemory implementation ----

    async def store(
        self,
        key: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a named memory entry.

        Args:
            key: Unique identifier.
            value: Content to store.
            metadata: Optional metadata dict.
        """
        self._entries[key] = MemoryEntry(
            key=key,
            value=value,
            metadata=metadata or {},
        )
        logger.debug("Stored memory: %s", key)

    async def search(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        """Simple keyword-based search over stored entries.

        Args:
            query: Search string.
            top_k: Maximum number of results.

        Returns:
            Matching MemoryEntry objects sorted by simple relevance.
        """
        results: list[MemoryEntry] = []
        query_lower = query.lower()

        for entry in self._entries.values():
            value_str = str(entry.value).lower()
            if query_lower in value_str or query_lower in entry.key.lower():
                entry.score = 1.0 if query_lower in entry.key.lower() else 0.5
                results.append(entry)

        results.sort(key=lambda e: e.score, reverse=True)
        return results[:top_k]

    async def forget(self, key: str) -> None:
        """Remove a stored entry.

        Args:
            key: Key of the entry to remove.
        """
        if key in self._entries:
            del self._entries[key]
            logger.debug("Forgot memory: %s", key)

    async def clear(self) -> None:
        """Remove all conversation history and stored entries."""
        self._history.clear()
        self._entries.clear()
        logger.debug("Cleared all conversation memory")
