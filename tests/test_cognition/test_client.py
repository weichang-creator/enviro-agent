"""Unit tests for DeepSeekClient — retry logic, streaming, error handling."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from enviro_agent.config import Settings
from enviro_agent.cognition.client import DeepSeekClient


@pytest.fixture
def settings() -> Settings:
    return Settings(
        deepseek_api_key="test-key",
        deepseek_model="deepseek-chat",
        workspace_root=".",
    )


@pytest.fixture
def client(settings: Settings) -> DeepSeekClient:
    return DeepSeekClient(settings)


# ---------------------------------------------------------------------------
# Helpers — build fake OpenAI stream chunks
# ---------------------------------------------------------------------------

def _token_chunk(content: str) -> MagicMock:
    """A stream chunk carrying a text token."""
    delta = MagicMock()
    delta.content = content
    delta.tool_calls = None
    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = None
    chunk = MagicMock()
    chunk.choices = [choice]
    return chunk


def _tool_call_chunk(name: str, arguments: str, index: int = 0, call_id: str = "call_1") -> MagicMock:
    """A stream chunk carrying a tool call delta."""
    tc = MagicMock()
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = arguments
    tc.id = call_id
    tc.index = index

    delta = MagicMock()
    delta.content = None
    delta.tool_calls = [tc]

    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = None

    chunk = MagicMock()
    chunk.choices = [choice]
    return chunk


def _done_chunk(finish_reason: str = "stop") -> MagicMock:
    """A stream chunk signalling completion."""
    delta = MagicMock()
    delta.content = None
    delta.tool_calls = None
    choice = MagicMock()
    choice.delta = delta
    choice.finish_reason = finish_reason
    chunk = MagicMock()
    chunk.choices = [choice]
    return chunk


def _chunk_with_no_choices() -> MagicMock:
    """A stream chunk with an empty choices list."""
    chunk = MagicMock()
    chunk.choices = []
    return chunk


def _chunk_with_no_delta() -> MagicMock:
    """A stream chunk whose choice has no delta."""
    choice = MagicMock()
    choice.delta = None
    choice.finish_reason = None
    chunk = MagicMock()
    chunk.choices = [choice]
    return chunk


def _make_async_stream(*chunks: MagicMock):
    """Create an async generator that yields the given chunks."""
    async def _gen():
        for c in chunks:
            yield c
    return _gen()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTokenStreaming:
    @pytest.mark.asyncio
    async def test_yields_tokens_from_chunks(self, client):
        chunks = [
            _token_chunk("Hello"),
            _token_chunk(" world"),
            _done_chunk("stop"),
        ]
        mock_create = AsyncMock(return_value=_make_async_stream(*chunks))

        with patch.object(client._client.chat.completions, "create", mock_create):
            events = [e async for e in client.chat_stream([{"role": "user", "content": "hi"}])]

        assert events == [
            {"type": "token", "content": "Hello"},
            {"type": "token", "content": " world"},
            {"type": "done", "finish_reason": "stop"},
        ]

    @pytest.mark.asyncio
    async def test_skips_chunk_with_no_choices(self, client):
        chunks = [_chunk_with_no_choices(), _token_chunk("x"), _done_chunk()]
        mock_create = AsyncMock(return_value=_make_async_stream(*chunks))

        with patch.object(client._client.chat.completions, "create", mock_create):
            events = [e async for e in client.chat_stream([{"role": "user", "content": "?"}])]

        assert len(events) == 2  # no-choices chunk is skipped
        assert events[0] == {"type": "token", "content": "x"}

    @pytest.mark.asyncio
    async def test_skips_chunk_with_no_delta(self, client):
        chunks = [_chunk_with_no_delta(), _token_chunk("y"), _done_chunk()]
        mock_create = AsyncMock(return_value=_make_async_stream(*chunks))

        with patch.object(client._client.chat.completions, "create", mock_create):
            events = [e async for e in client.chat_stream([{"role": "user", "content": "?"}])]

        assert events == [
            {"type": "token", "content": "y"},
            {"type": "done", "finish_reason": "stop"},
        ]

    @pytest.mark.asyncio
    async def test_model_override_passed_to_api(self, client):
        chunks = [_done_chunk()]
        mock_create = AsyncMock(return_value=_make_async_stream(*chunks))

        with patch.object(client._client.chat.completions, "create", mock_create):
            _ = [e async for e in client.chat_stream(
                [{"role": "user", "content": "hi"}], model="deepseek-reasoner"
            )]

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["model"] == "deepseek-reasoner"


class TestToolCallStreaming:
    @pytest.mark.asyncio
    async def test_yields_tool_call_events(self, client):
        chunks = [
            _tool_call_chunk("search", '{"query":', index=0, call_id="c1"),
            _tool_call_chunk("search", '"air quality"}', index=0, call_id="c1"),
            _done_chunk("tool_calls"),
        ]
        mock_create = AsyncMock(return_value=_make_async_stream(*chunks))

        with patch.object(client._client.chat.completions, "create", mock_create):
            events = [e async for e in client.chat_stream([{"role": "user", "content": "find data"}])]

        assert events[0] == {
            "type": "tool_call",
            "name": "search",
            "arguments": '{"query":',
            "id": "c1",
            "index": 0,
        }
        assert events[1]["type"] == "tool_call"
        assert events[1]["arguments"] == '"air quality"}'
        assert events[2] == {"type": "done", "finish_reason": "tool_calls"}

    @pytest.mark.asyncio
    async def test_handles_tool_call_without_function(self, client):
        tc = MagicMock()
        tc.function = None
        delta = MagicMock()
        delta.content = None
        delta.tool_calls = [tc]
        choice = MagicMock()
        choice.delta = delta
        choice.finish_reason = "tool_calls"
        chunk = MagicMock()
        chunk.choices = [choice]

        mock_create = AsyncMock(return_value=_make_async_stream(chunk))

        with patch.object(client._client.chat.completions, "create", mock_create):
            events = [e async for e in client.chat_stream([{"role": "user", "content": "x"}])]

        # No tool_call event yielded (tc.function is None), only done
        assert events == [{"type": "done", "finish_reason": "tool_calls"}]


class TestRetryLogic:
    @pytest.mark.asyncio
    async def test_retries_on_api_error(self, client):
        """Fails on attempts 1 and 2, succeeds on attempt 3."""
        call_count = 0

        async def flaky_create(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError(f"attempt {call_count} failed")
            return _make_async_stream(_done_chunk("stop"))

        mock_create = AsyncMock(side_effect=flaky_create)

        with patch.object(client._client.chat.completions, "create", mock_create):
            events = [e async for e in client.chat_stream([{"role": "user", "content": "hi"}])]

        assert call_count == 3
        assert events == [{"type": "done", "finish_reason": "stop"}]

    @pytest.mark.asyncio
    async def test_exhausts_retries_and_yields_error(self, client):
        """After 3 failed attempts, yields an error event."""
        call_count = 0

        async def always_fail(**kwargs):
            nonlocal call_count
            call_count += 1
            raise TimeoutError("API timeout")

        mock_create = AsyncMock(side_effect=always_fail)

        with patch.object(client._client.chat.completions, "create", mock_create):
            events = [e async for e in client.chat_stream([{"role": "user", "content": "hi"}])]

        assert call_count == 3
        assert len(events) == 1
        assert events[0]["type"] == "error"
        assert "API timeout" in events[0]["message"]

    @pytest.mark.asyncio
    async def test_retry_respects_exponential_backoff(self, client):
        """Retries use escalating wait times (2s, 5s, 10s)."""
        call_count = 0
        sleep_durations = []

        async def fail_then_succeed(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError()
            return _make_async_stream(_done_chunk())

        mock_create = AsyncMock(side_effect=fail_then_succeed)

        with patch.object(client._client.chat.completions, "create", mock_create):
            with patch("asyncio.sleep") as mock_sleep:
                mock_sleep.return_value = None  # don't actually sleep
                _ = [e async for e in client.chat_stream([{"role": "user", "content": "hi"}])]
                sleep_durations = [args[0] for args, _ in mock_sleep.call_args_list]

        assert sleep_durations == [2, 5]


class TestToolsParam:
    @pytest.mark.asyncio
    async def test_passes_tools_and_tool_choice_to_api(self, client):
        chunks = [_done_chunk()]
        mock_create = AsyncMock(return_value=_make_async_stream(*chunks))
        tools = [{"type": "function", "function": {"name": "search"}}]

        with patch.object(client._client.chat.completions, "create", mock_create):
            _ = [e async for e in client.chat_stream(
                [{"role": "user", "content": "x"}], tools=tools
            )]

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["tools"] == tools
        assert call_kwargs["tool_choice"] == "auto"

    @pytest.mark.asyncio
    async def test_no_tool_choice_without_tools(self, client):
        chunks = [_done_chunk()]
        mock_create = AsyncMock(return_value=_make_async_stream(*chunks))

        with patch.object(client._client.chat.completions, "create", mock_create):
            _ = [e async for e in client.chat_stream([{"role": "user", "content": "x"}])]

        call_kwargs = mock_create.call_args.kwargs
        assert "tool_choice" not in call_kwargs
        assert "tools" not in call_kwargs
