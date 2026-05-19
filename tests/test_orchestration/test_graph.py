"""Integration tests for AgentGraph and its helpers."""

from unittest.mock import MagicMock

import pytest

from enviro_agent.config import Settings
from enviro_agent.memory.conversation import ConversationMemory
from enviro_agent.orchestration.graph import AgentGraph, _extract_role_content
from enviro_agent.orchestration.state import AgentState, create_initial_state
from enviro_agent.tools.registry import ToolRegistry


class TestExtractRoleContent:
    def test_from_dict(self):
        role, content = _extract_role_content({"role": "user", "content": "hello"})
        assert role == "user"
        assert content == "hello"

    def test_from_langchain_object(self):
        msg = MagicMock()
        msg.type = "human"
        msg.content = "hi there"
        role, content = _extract_role_content(msg)
        assert role == "user"
        assert content == "hi there"

    def test_from_object_without_type(self):
        msg = MagicMock(spec=[])  # no type attribute
        role, content = _extract_role_content(msg)
        assert role == ""

    def test_from_empty_dict(self):
        role, content = _extract_role_content({})
        assert role == ""

    def test_ai_type_maps_to_assistant(self):
        msg = MagicMock()
        msg.type = "ai"
        msg.content = "response"
        role, content = _extract_role_content(msg)
        assert role == "assistant"

    def test_tool_type_maps_to_tool(self):
        msg = MagicMock()
        msg.type = "tool"
        msg.content = "result"
        role, content = _extract_role_content(msg)
        assert role == "tool"


class TestCreateInitialState:
    def test_with_explicit_session_id(self):
        state = create_initial_state("hello", session_id="my-session")
        assert state["session_id"] == "my-session"
        assert state["messages"] == [{"role": "user", "content": "hello"}]
        assert state["iteration_count"] == 0
        assert state["tool_calls"] is None
        assert state["observation"] is None

    def test_without_session_id_generates_one(self):
        state = create_initial_state("hello")
        assert len(state["session_id"]) == 8
        assert state["messages"] == [{"role": "user", "content": "hello"}]

    def test_all_required_keys_present(self):
        state = create_initial_state("query")
        for key in AgentState.__required_keys__:
            assert key in state


class TestAgentGraphInit:
    def test_default_initialization(self):
        graph = AgentGraph()
        assert isinstance(graph.settings, Settings)
        assert graph.client is not None
        assert graph.tool_registry is not None
        assert graph.max_iterations > 0

    def test_custom_client_and_registry(self):
        from enviro_agent.cognition.client import DeepSeekClient

        settings = Settings(deepseek_api_key="test")
        client = DeepSeekClient(settings)
        registry = ToolRegistry()
        graph = AgentGraph(client=client, tool_registry=registry)
        assert graph.client is client
        assert graph.tool_registry is registry

    def test_with_memory(self):
        memory = ConversationMemory(window_size=5)
        graph = AgentGraph(memory=memory)
        assert graph.memory is memory

    def test_with_custom_settings(self):
        settings = Settings(deepseek_api_key="k", max_iterations=5)
        graph = AgentGraph(settings=settings)
        assert graph.max_iterations == 5

    def test_max_iterations_capped_at_30(self):
        settings = Settings(deepseek_api_key="k", max_iterations=100)
        graph = AgentGraph(settings=settings)
        assert graph.max_iterations == 30

    def test_graph_is_compiled(self):
        graph = AgentGraph()
        # The compiled LangGraph graph has known attributes
        assert hasattr(graph._graph, "ainvoke")
        assert hasattr(graph._graph, "astream")

    def test_security_is_configured(self):
        settings = Settings(
            deepseek_api_key="k",
            auto_approve_safe_ops=True,
            require_approval_moderate=False,
        )
        graph = AgentGraph(settings=settings)
        assert graph.security.auto_approve_safe is True
        assert graph.security.require_moderate is False

    def test_router_is_configured_from_settings(self):
        settings = Settings(
            deepseek_api_key="k",
            deepseek_model="chat-model",
            deepseek_reasoner_model="reasoner-model",
        )
        graph = AgentGraph(settings=settings)
        assert graph.router.fast_model == "chat-model"
        assert graph.router.slow_model == "reasoner-model"
