"""AgentGraph — builds the LangGraph StateGraph for the ReAct loop."""

import logging
from functools import partial
from typing import Any, AsyncGenerator

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.cognition.thinking_router import ThinkingRouter
from enviro_agent.config import Settings
from enviro_agent.crosscutting.security import SecurityManager
from enviro_agent.memory.conversation import ConversationMemory
from enviro_agent.orchestration.nodes import (
    act_node,
    decide_node,
    respond_node,
    think_node,
)
from enviro_agent.orchestration.state import AgentState, create_initial_state
from enviro_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

ROLE_MAP = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
}


def _extract_role_content(msg: Any) -> tuple[str, str]:
    """Extract role and content from either a dict or LangChain message object."""
    if isinstance(msg, dict):
        return msg.get("role", ""), msg.get("content", "")
    if hasattr(msg, "type") and hasattr(msg, "content"):
        role = ROLE_MAP.get(getattr(msg, "type", ""), "unknown")
        return role, getattr(msg, "content", "")
    return "", ""


class AgentGraph:
    """Manages the ReAct agent graph lifecycle with persistent state.

    Builds a LangGraph StateGraph with nodes: think, act, respond,
    and a conditional edge from decide routing to act or respond.
    Uses MemorySaver for multi-turn state persistence and
    ConversationMemory for long-term context.

    Attributes:
        client: The DeepSeek API client.
        tool_registry: Tool registry for schema generation and execution.
        security: Security manager for operation grading.
        memory: Optional ConversationMemory for multi-session context.
        router: ThinkingRouter for fast/slow model dispatch.
        settings: Application settings.
        max_iterations: Safety cap on ReAct loop iterations.
    """

    def __init__(
        self,
        client: DeepSeekClient | None = None,
        tool_registry: ToolRegistry | None = None,
        settings: Settings | None = None,
        memory: ConversationMemory | None = None,
    ) -> None:
        settings = settings or Settings()
        self.settings = settings
        self.client = client or DeepSeekClient(settings)
        self.tool_registry = tool_registry or ToolRegistry()
        self.security = SecurityManager(
            auto_approve_safe=settings.auto_approve_safe_ops,
            require_moderate=settings.require_approval_moderate,
        )
        self.memory = memory
        self.router = ThinkingRouter(
            fast_model=settings.deepseek_model,
            slow_model=settings.deepseek_reasoner_model,
        )
        self.max_iterations = min(settings.max_iterations, 30)
        self._checkpointer = MemorySaver()
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        graph.add_node(
            "think",
            partial(
                think_node,
                client=self.client,
                tool_registry=self.tool_registry,
                router=self.router,
            ),
        )
        graph.add_node(
            "act",
            partial(
                act_node,
                tool_registry=self.tool_registry,
                security=self.security,
            ),
        )
        graph.add_node("respond", respond_node)

        graph.set_entry_point("think")

        graph.add_conditional_edges(
            "think",
            partial(decide_node, max_iterations=self.max_iterations),
            {"act": "act", "respond": "respond"},
        )
        graph.add_edge("act", "think")
        graph.add_edge("respond", END)

        return graph.compile(checkpointer=self._checkpointer)

    async def run(
        self,
        user_input: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute the ReAct loop for a single user input.

        Args:
            user_input: The user's message.
            session_id: Optional session identifier for checkpointing.

        Returns:
            Final AgentState dict after the loop completes.
        """
        initial_state = create_initial_state(user_input, session_id)
        config = {"configurable": {"thread_id": initial_state["session_id"]}}
        final_state = await self._graph.ainvoke(initial_state, config)

        # Persist messages to memory after completion
        if self.memory:
            await self._save_to_memory(final_state)

        return final_state

    async def run_stream(
        self,
        user_input: str,
        session_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Execute the ReAct loop and stream events as they happen.

        Yields events:
            {"type": "token", "content": str}
            {"type": "tool_start", "name": str}
            {"type": "tool_end", "name": str, "content": str}
            {"type": "done"}
            {"type": "error", "message": str}

        Args:
            user_input: The user's message.
            session_id: Optional session identifier for checkpointing.

        Yields:
            Streamed events from the agent graph execution.
        """
        initial_state = create_initial_state(user_input, session_id)
        config = {"configurable": {"thread_id": initial_state["session_id"]}}

        final_state_for_memory: dict[str, Any] | None = None

        try:
            async for event in self._graph.astream(
                initial_state,
                config,
                stream_mode="values",
            ):
                if not isinstance(event, dict):
                    continue

                final_state_for_memory = event

                messages = event.get("messages", [])
                if messages:
                    last_msg = messages[-1]
                    role, content = _extract_role_content(last_msg)

                    if role == "assistant" and content:
                        yield {"type": "token", "content": content}

                    if role == "tool" and content:
                        name = (
                            getattr(last_msg, "name", "tool")
                            if hasattr(last_msg, "name")
                            else "tool"
                        )
                        yield {
                            "type": "tool_end",
                            "name": name,
                            "content": content,
                        }

                tool_calls = event.get("tool_calls")
                if tool_calls:
                    for tc in tool_calls:
                        yield {
                            "type": "tool_start",
                            "name": tc.get("name", "unknown"),
                        }

            yield {"type": "done"}

            # Persist messages to memory after completion
            if self.memory and final_state_for_memory:
                await self._save_to_memory(final_state_for_memory)

        except Exception as exc:
            logger.error("Agent graph execution failed: %s", exc)
            yield {"type": "error", "message": str(exc)}

    async def _save_to_memory(self, state: dict[str, Any]) -> None:
        """Extract messages from final state and persist to ConversationMemory."""
        if not self.memory:
            return
        messages = state.get("messages", [])
        for msg in messages:
            role, content = _extract_role_content(msg)
            if role in ("user", "assistant") and content:
                # Only add messages not already in memory (dedup by checking last N)
                existing = self.memory.get_history()
                if not any(
                    _extract_role_content(m) == (role, content) for m in existing
                ):
                    await self.memory.add_message(role, content)
