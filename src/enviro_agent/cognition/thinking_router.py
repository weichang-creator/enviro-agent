"""Thinking router — fast/slow model dispatch for cost optimization."""

import logging

logger = logging.getLogger(__name__)

SLOW_KEYWORDS = (
    "analyze", "compare", "research", "review", "summarize",
    "explain in detail", "write a report", "design", "evaluate",
    "diagnose", "debug", "optimize",
)

SLOW_MIN_LENGTH = 500


class ThinkingRouter:
    """Routes queries to the appropriate model (fast or slow reasoning).

    Attributes:
        fast_model: Model name for quick, cheap responses.
        slow_model: Model name for complex, multi-step reasoning.
    """

    def __init__(
        self,
        fast_model: str = "deepseek-chat",
        slow_model: str = "deepseek-reasoner",
    ) -> None:
        self.fast_model = fast_model
        self.slow_model = slow_model

    def classify(self, query: str) -> str:
        """Determine which model to use for a given query.

        Args:
            query: The user's input text.

        Returns:
            Model name to use (fast_model or slow_model).
        """
        lower = query.lower()

        for keyword in SLOW_KEYWORDS:
            if keyword in lower:
                logger.debug("Slow model selected due to keyword: '%s'", keyword)
                return self.slow_model

        if len(query) > SLOW_MIN_LENGTH:
            logger.debug(
                "Slow model selected due to length: %d chars", len(query)
            )
            return self.slow_model

        return self.fast_model
