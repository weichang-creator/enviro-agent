"""Integration tests for orchestration node functions."""

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.crosscutting.security import SecurityManager
from enviro_agent.orchestration.nodes import (
    _convert_lc_tool_calls,
    _serialize_messages,
    act_node,
    decide_node,
    respond_node,
)
from enviro_agent.orchestration.state import AgentState
from enviro_agent.tools.base import BaseTool, ToolResult
from enviro_agent.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

class _EchoTool(BaseTool):
    name = "echo"
    description = "Echoes input back."
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    async def execute(self, text: str = "", **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, content=f"echo: {text}")


class _FailingTool(BaseTool):
    name = "failer"
    description = "Always fails."
    parameters = {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=False, content="", error="intentional failure")


def _make_state(**overrides: Any) -> AgentState:
    defaults: dict[str, Any] = {
        "messages": [{"role": "user", "content": "hello"}],
        "iteration_count": 0,
        "tool_calls": None,
        "observation": None,
        "session_id": "test-session",
    }
    defaults.update(overrides)
    return AgentState(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _convert_lc_tool_calls
# ---------------------------------------------------------------------------

class TestConvertLCToolCalls:
    def test_converts_langchain_format_to_openai(self):
        lc_calls = [
            {
                "name": "read_file",
                "args": {"path": "data.csv"},
                "id": "call_1",
                "type": "tool_call",
            },
            {
                "name": "bash",
                "args": {"command": "ls"},
                "id": "call_2",
                "type": "tool_call",
            },
        ]
        result = _convert_lc_tool_calls(lc_calls)
        assert len(result) == 2
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "read_file"
        assert json.loads(result[0]["function"]["arguments"]) == {"path": "data.csv"}

    def test_handles_empty_args(self):
        result = _convert_lc_tool_calls([
            {"name": "ping", "args": {}, "id": "c1", "type": "tool_call"}
        ])
        assert result[0]["function"]["arguments"] == "{}"

    def test_empty_list_returns_empty(self):
        assert _convert_lc_tool_calls([]) == []


# ---------------------------------------------------------------------------
# _serialize_messages
# ---------------------------------------------------------------------------

class TestSerializeMessages:
    def test_passes_through_openai_format_dicts(self):
        msgs = [{"role": "user", "content": "hi"}]
        result = _serialize_messages(msgs)
        assert result == [{"role": "user", "content": "hi"}]

    def test_converts_type_field_to_role(self):
        msgs = [{"type": "human", "content": "hello"}]
        result = _serialize_messages(msgs)
        assert result[0]["role"] == "user"
        assert "type" not in result[0]

    def test_converts_ai_type_to_assistant_role(self):
        msgs = [{"type": "ai", "content": "I am a bot"}]
        result = _serialize_messages(msgs)
        assert result[0]["role"] == "assistant"

    def test_converts_tool_call_format_inside_dict(self):
        msgs = [{
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"name": "list_dir", "args": {"path": "."}, "id": "c1", "type": "tool_call"},
            ],
        }]
        result = _serialize_messages(msgs)
        tc = result[0]["tool_calls"][0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "list_dir"

    def test_model_dump_objects(self):
        msg = MagicMock()
        msg.model_dump.return_value = {"type": "human", "content": "hello"}
        result = _serialize_messages([msg])
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "hello"

    def test_dict_objects(self):
        msg = MagicMock(spec=["dict"])
        msg.dict.return_value = {"type": "ai", "content": "response"}
        # Ensure no model_dump attr
        del msg.model_dump
        result = _serialize_messages([msg])
        assert result[0]["role"] == "assistant"

    def test_unknown_objects_become_user_messages(self):
        result = _serialize_messages([42])
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "42"

    def test_preserves_tool_call_id_on_tool_messages(self):
        msg = MagicMock()
        msg.model_dump.return_value = {
            "type": "tool",
            "content": "result text",
            "tool_call_id": "call_abc",
        }
        result = _serialize_messages([msg])
        assert result[0]["tool_call_id"] == "call_abc"


# ---------------------------------------------------------------------------
# decide_node
# ---------------------------------------------------------------------------

class TestDecideNode:
    def test_routes_to_act_when_tool_calls_present(self):
        state = _make_state(tool_calls=[{"name": "echo", "arguments": "{}"}])
        assert decide_node(state) == "act"

    def test_routes_to_respond_when_no_tool_calls(self):
        state = _make_state(tool_calls=None)
        assert decide_node(state) == "respond"

    def test_routes_to_respond_when_max_iterations_exceeded(self):
        state = _make_state(iteration_count=15, tool_calls=[{"name": "echo"}])
        assert decide_node(state, max_iterations=15) == "respond"

    def test_custom_max_iterations(self):
        state = _make_state(iteration_count=2, tool_calls=[{"name": "x"}])
        assert decide_node(state, max_iterations=5) == "act"


# ---------------------------------------------------------------------------
# respond_node
# ---------------------------------------------------------------------------

class TestRespondNode:
    def test_returns_empty_dict(self):
        state = _make_state()
        assert respond_node(state) == {}


# ---------------------------------------------------------------------------
# act_node
# ---------------------------------------------------------------------------

class TestActNode:
    @pytest.fixture
    def registry(self) -> ToolRegistry:
        r = ToolRegistry()
        r.register(_EchoTool())
        r.register(_FailingTool())
        return r

    @pytest.fixture
    def security(self) -> SecurityManager:
        return SecurityManager(auto_approve_safe=True, require_moderate=False)

    async def test_no_tool_calls_returns_early(self, registry, security):
        state = _make_state(tool_calls=None)
        result = await act_node(state, registry, security)
        assert result["observation"] == "No tool calls to execute."

    async def test_executes_tool_and_returns_observation(self, registry, security):
        state = _make_state(tool_calls=[
            {"name": "echo", "arguments": '{"text": "hello world"}', "id": "call_1"}
        ])
        result = await act_node(state, registry, security)
        assert "echo: hello world" in result["observation"]
        assert result["tool_calls"] is None  # cleared to prevent infinite loop

    async def test_tool_error_returns_error_message(self, registry, security):
        state = _make_state(tool_calls=[
            {"name": "failer", "arguments": "{}", "id": "call_1"}
        ])
        result = await act_node(state, registry, security)
        assert "[Error: intentional failure]" in result["observation"]

    async def test_blocked_operation(self, registry):
        security = SecurityManager(auto_approve_safe=True, require_moderate=True)
        state = _make_state(tool_calls=[
            {"name": "echo", "arguments": '{"text": "hi"}', "id": "call_1"}
        ])
        result = await act_node(state, registry, security)
        # Blocked ops now set pending_approval instead of [BLOCKED] text
        assert result.get("pending_approval")
        assert len(result["pending_approval"]) == 1
        assert result["pending_approval"][0]["name"] == "echo"
        assert result["tool_calls"] is None  # cleared to prevent infinite loop

    async def test_produces_tool_messages(self, registry, security):
        state = _make_state(tool_calls=[
            {"name": "echo", "arguments": '{"text": "x"}', "id": "call_x"}
        ])
        result = await act_node(state, registry, security)
        msgs = result["messages"]
        assert len(msgs) == 1
        assert msgs[0]["role"] == "tool"
        assert msgs[0]["tool_call_id"] == "call_x"

    async def test_arguments_as_dict_not_string(self, registry, security):
        state = _make_state(tool_calls=[
            {"name": "echo", "arguments": {"text": "raw dict"}, "id": "c1"}
        ])
        result = await act_node(state, registry, security)
        assert "echo: raw dict" in result["observation"]

    async def test_invalid_json_arguments_fallback_to_empty(self, registry, security):
        state = _make_state(tool_calls=[
            {"name": "echo", "arguments": "not valid json", "id": "c1"}
        ])
        result = await act_node(state, registry, security)
        assert "echo: " in result["observation"]


# ---------------------------------------------------------------------------
# think_node (with mock client)
# ---------------------------------------------------------------------------

class MockChatStream:
    """Configurable async generator that yields DeepSeek-style events."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._events = events

    async def __aiter__(self):
        for ev in self._events:
            yield ev


class TestThinkNode:
    @pytest.fixture
    def mock_client(self) -> DeepSeekClient:
        client = MagicMock(spec=DeepSeekClient)
        return client

    @pytest.fixture
    def registry(self) -> ToolRegistry:
        r = ToolRegistry()
        r.register(_EchoTool())
        return r

    @pytest.fixture
    def state(self) -> AgentState:
        return _make_state()

    async def test_text_response(self, mock_client, registry, state):
        mock_client.chat_stream.return_value = MockChatStream([
            {"type": "token", "content": "Hello"},
            {"type": "token", "content": " World"},
            {"type": "done", "finish_reason": "stop"},
        ])
        from enviro_agent.orchestration.nodes import think_node

        result = await think_node(state, mock_client, registry)
        assert result["tool_calls"] is None
        msgs = result["messages"]
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        assert msgs[0]["content"] == "Hello World"

    async def test_tool_call_response(self, mock_client, registry, state):
        mock_client.chat_stream.return_value = MockChatStream([
            {
                "type": "tool_call",
                "name": "echo",
                "arguments": '{"text":',
                "id": "call_1",
                "index": 0,
            },
            {
                "type": "tool_call",
                "name": "echo",
                "arguments": ' "test"}',
                "id": "call_1",
                "index": 0,
            },
            {"type": "done", "finish_reason": "tool_calls"},
        ])
        from enviro_agent.orchestration.nodes import think_node

        result = await think_node(state, mock_client, registry)
        assert result["tool_calls"] is not None
        assert len(result["tool_calls"]) == 1
        tc = result["tool_calls"][0]
        assert tc["name"] == "echo"
        assert tc["arguments"] == {"text": "test"}
        # Check embedded in assistant message (LC format for LangGraph)
        msg = result["messages"][0]
        assert msg["tool_calls"][0]["name"] == "echo"
        assert msg["tool_calls"][0]["type"] == "tool_call"

    async def test_error_event(self, mock_client, registry, state):
        mock_client.chat_stream.return_value = MockChatStream([
            {"type": "error", "message": "API timeout"},
        ])
        from enviro_agent.orchestration.nodes import think_node

        result = await think_node(state, mock_client, registry)
        assert "[Error: API timeout]" in result["messages"][0]["content"]

    async def test_router_classifies_and_selects_model(self, mock_client, registry, state):
        mock_client.chat_stream.return_value = MockChatStream([
            {"type": "token", "content": "ok"},
            {"type": "done", "finish_reason": "stop"},
        ])
        from enviro_agent.cognition.thinking_router import ThinkingRouter
        from enviro_agent.orchestration.nodes import think_node

        router = ThinkingRouter(fast_model="fast", slow_model="slow")
        result = await think_node(state, mock_client, registry, router=router)
        # Router should classify "hello" → fast model
        call_kwargs = mock_client.chat_stream.call_args
        assert call_kwargs is not None
        # Model should be passed to chat_stream
        _, kwargs = call_kwargs
        assert kwargs["model"] in ("fast", "slow")

    async def test_no_router_uses_none_model(self, mock_client, registry, state):
        mock_client.chat_stream.return_value = MockChatStream([
            {"type": "token", "content": "ok"},
            {"type": "done", "finish_reason": "stop"},
        ])
        from enviro_agent.orchestration.nodes import think_node

        result = await think_node(state, mock_client, registry, router=None)
        call_kwargs = mock_client.chat_stream.call_args
        _, kwargs = call_kwargs
        assert kwargs.get("model") is None
