"""LLM-based context summarization for long conversations."""

import logging
from typing import Any

from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.memory.base import MemoryEntry

logger = logging.getLogger(__name__)

SUMMARIZE_PROMPT = """\
Summarize the following conversation into a concise context note. \
Preserve key facts, decisions, and the current task state. \
Output only the summary, no preamble.

Conversation:
{messages}
"""


class Summarizer:
    """Compresses older conversation messages into a summary.

    When the conversation history exceeds the model's context budget,
    the summarizer condenses older turns into a single system-message
    that preserves context without consuming excessive tokens.

    Attributes:
        client: The DeepSeek API client for generating summaries.
    """

    def __init__(self, client: DeepSeekClient) -> None:
        self._client = client

    async def summarize(
        self,
        messages: list[dict[str, Any]],
        keep_last: int = 4,
    ) -> str:
        """Compress older messages into a summary, preserving recent turns.

        Args:
            messages: Full conversation message history.
            keep_last: Number of recent messages to keep intact (not summarized).

        Returns:
            A compressed summary string of the older conversation.
        """
        if len(messages) <= keep_last:
            return ""

        to_summarize = messages[:-keep_last] if keep_last else messages[:]
        conversation_text = "\n".join(
            f"[{m.get('role', '?')}] {m.get('content', '')}"
            for m in to_summarize
        )

        prompt = SUMMARIZE_PROMPT.format(messages=conversation_text)
        summary_parts: list[str] = []

        async for event in self._client.chat_stream(
            [{"role": "user", "content": prompt}],
            model="deepseek-chat",
        ):
            if event["type"] == "token":
                summary_parts.append(event["content"])
            elif event["type"] == "error":
                logger.warning("Summarization failed: %s", event["message"])
                return ""

        return "".join(summary_parts)

    async def compress_history(
        self,
        messages: list[dict[str, Any]],
        keep_last: int = 4,
    ) -> list[dict[str, Any]]:
        """Return a compressed version of the message history.

        Replaces older messages with a single system summary while keeping
        the most recent messages intact.

        Args:
            messages: Full conversation message history.
            keep_last: Number of recent messages to preserve.

        Returns:
            List of messages with older turns replaced by a summary.
        """
        summary = await self.summarize(messages, keep_last=keep_last)
        if not summary:
            return messages

        compressed: list[dict[str, Any]] = [
            {"role": "system", "content": f"[Context from earlier: {summary}]"}
        ]
        compressed.extend(messages[-keep_last:])
        return compressed

    async def compress_to_memory(
        self,
        messages: list[dict[str, Any]],
        memory_key: str,
    ) -> MemoryEntry:
        """Summarize conversation and store as a named memory entry.

        Args:
            messages: Messages to summarize.
            memory_key: Key for the resulting memory entry.

        Returns:
            MemoryEntry with the compiled summary.
        """
        summary = await self.summarize(messages, keep_last=0)
        return MemoryEntry(
            key=memory_key,
            value=summary,
            metadata={"type": "conversation_summary", "message_count": len(messages)},
        )
