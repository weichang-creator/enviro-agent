"""Token counting and context budget management.

Uses a simple character-based approximation when tiktoken is not available.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

APPROX_CHARS_PER_TOKEN = 4


def count_tokens(messages: list[dict[str, Any]]) -> int:
    """Approximate the total token count of a message list.

    Args:
        messages: List of message dicts with 'content' keys.

    Returns:
        Estimated token count.
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += len(content) // APPROX_CHARS_PER_TOKEN
        elif isinstance(content, list):
            # Multimodal content blocks
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text", "")
                    total += len(text) // APPROX_CHARS_PER_TOKEN
    return max(total, 1)


def budget_left(
    messages: list[dict[str, Any]],
    max_tokens: int = 4096,
) -> int:
    """Compute remaining token budget.

    Args:
        messages: Current message history.
        max_tokens: Model's maximum context token count.

    Returns:
        Approximate number of tokens still available.
    """
    used = count_tokens(messages)
    return max(0, max_tokens - used)


def should_compress(
    messages: list[dict[str, Any]],
    threshold_ratio: float = 0.8,
    max_tokens: int = 4096,
) -> bool:
    """Check if message history should be compressed.

    Args:
        messages: Current message history.
        threshold_ratio: Fraction of max_tokens that triggers compression.
        max_tokens: Model's maximum context token count.

    Returns:
        True if compression is recommended.
    """
    used = count_tokens(messages)
    threshold = int(max_tokens * threshold_ratio)
    return used >= threshold
