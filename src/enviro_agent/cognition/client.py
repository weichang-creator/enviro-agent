"""DeepSeek API client wrapping the OpenAI-compatible interface."""

import asyncio
import logging
from typing import Any, AsyncGenerator

from openai import AsyncOpenAI

from enviro_agent.config import Settings

logger = logging.getLogger(__name__)

EventStream = AsyncGenerator[dict[str, Any], None]


class DeepSeekClient:
    """Async wrapper around the DeepSeek API via the OpenAI Python SDK.

    Args:
        settings: Application settings containing API credentials and model name.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = AsyncOpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            max_retries=2,
        )
        self._model = settings.deepseek_model

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
    ) -> EventStream:
        """Stream chat completions from DeepSeek.

        Yields dicts with keys:
            {"type": "token", "content": str}
            {"type": "tool_call", "name": str, "arguments": str}
            {"type": "done", "finish_reason": str}
            {"type": "error", "message": str}

        Args:
            messages: List of OpenAI-format message dicts.
            tools: Optional list of OpenAI-format tool schemas.
            model: Override the default model.
        """
        model = model or self._model
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "max_tokens": self._settings.max_tokens_per_turn,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_error = None
        for attempt in range(3):
            try:
                stream = await self._client.chat.completions.create(**kwargs)
                async for chunk in stream:
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if delta is None:
                        continue

                    if delta.content:
                        yield {"type": "token", "content": delta.content}

                    if delta.tool_calls:
                        for tc in delta.tool_calls:
                            if tc.function:
                                yield {
                                    "type": "tool_call",
                                    "name": tc.function.name or "",
                                    "arguments": tc.function.arguments or "",
                                    "id": tc.id or "",
                                    "index": tc.index or 0,
                                }

                    finish = chunk.choices[0].finish_reason
                    if finish:
                        yield {"type": "done", "finish_reason": finish}
                        return

                return

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "DeepSeek API error (attempt %d/3): %s", attempt + 1, exc
                )
                if attempt < 2:
                    await asyncio.sleep(2**attempt)

        logger.error("DeepSeek API call failed after 3 attempts: %s", last_error)
        yield {"type": "error", "message": str(last_error)}
