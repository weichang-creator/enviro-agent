"""In-memory conversation history with sliding window."""

import logging
from collections import deque
from typing import Any

from enviro_agent.memory.base import BaseMemory, MemoryEntry

logger = logging.getLogger(__name__)


class ConversationMemory(BaseMemory):
    """Sliding-window conversation memory backed by a deque.

    Attributes:
        window_size: Maximum number of conversation turns to retain.
    """

    def __init__(self, window_size: int = 20) -> None:
        super().__init__()
        self._history: deque[dict[str, Any]] = deque(maxlen=window_size)
        self._entries: dict[str, MemoryEntry] = {}

    async def add_message(self, role: str, content: str) -> None:
        """Add a single message to the conversation history.

        Args:
            role: Message role (user, assistant, system, tool).
            content: Message content.
        """
        self._history.append({"role": role, "content": content})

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
