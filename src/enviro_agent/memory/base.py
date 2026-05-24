"""Base memory abstraction."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MemoryEntry:
    """A single entry in the memory store.

    Attributes:
        key: Unique identifier for the memory.
        value: The stored content.
        metadata: Optional metadata dict (tags, timestamps, etc.).
        score: Relevance score from search (0.0 to 1.0).
    """

    key: str
    value: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def __getitem__(self, item: str) -> Any:
        """Dict-style access for backwards compatibility (entry["key"])."""
        if item == "key":
            return self.key
        if item == "value":
            return self.value
        if item == "metadata":
            return self.metadata
        if item == "score":
            return self.score
        raise KeyError(item)


class BaseMemory(ABC):
    """Abstract interface for memory backends.

    Layers above the memory layer (orchestration, interface) depend on this
    interface, not on concrete implementations.
    """

    @abstractmethod
    async def store(
        self,
        key: str,
        value: Any,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist a memory entry.

        Args:
            key: Unique identifier.
            value: Content to store.
            metadata: Optional metadata dict.
        """
        ...

    @abstractmethod
    async def search(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        """Search for relevant memories.

        Args:
            query: Search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of matching MemoryEntry objects sorted by relevance.
        """
        ...

    @abstractmethod
    async def forget(self, key: str) -> None:
        """Remove a specific memory by key.

        Args:
            key: The memory key to remove.
        """
        ...

    @abstractmethod
    async def clear(self) -> None:
        """Remove all stored memories."""
        ...
