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
from enviro_agent.crosscutting.metacognition import Metacognition
from enviro_agent.memory.summarizer import Summarizer
from enviro_agent.orchestration.nodes import (
    act_node,
    decide_node,
    evaluate_node,
    respond_node,
    think_node,
)
from enviro_agent.orchestration.state import AgentState, create_initial_state
from enviro_agent.orchestration.task_decomposer import TaskDecomposer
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
        self.loom: Any | None = None  # Set by the caller (GradioApp)
        self.router = ThinkingRouter(
            fast_model=settings.deepseek_model,
            slow_model=settings.deepseek_reasoner_model,
        )
        self.max_iterations = min(settings.max_iterations, 30)
        self._checkpointer = MemorySaver()
        self._decomposer = TaskDecomposer(self.client)
        self._metacognition = Metacognition(self.client)
        self._summarizer = Summarizer(self.client)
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
                summarizer=self._summarizer,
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
        graph.add_node(
            "evaluate",
            partial(evaluate_node, metacognition=self._metacognition),
        )

        graph.set_entry_point("think")

        graph.add_conditional_edges(
            "think",
            partial(decide_node, max_iterations=self.max_iterations),
            {"act": "act", "respond": "respond"},
        )
        graph.add_edge("act", "evaluate")
        graph.add_edge("evaluate", "think")
        graph.add_edge("respond", END)

        return graph.compile(checkpointer=self._checkpointer)

    async def run(
        self,
        user_input: str,
        session_id: str | None = None,
        prompt_mode: str | None = None,
        decompose: bool = False,
    ) -> dict[str, Any]:
        """Execute the ReAct loop for a single user input.

        Args:
            user_input: The user's message.
            session_id: Optional session identifier for checkpointing.
            prompt_mode: Optional system prompt mode key. Defaults to settings.
            decompose: If True, use LLM to break the task into subtasks first.

        Returns:
            Final AgentState dict after the loop completes.
        """
        augmented_input = user_input
        if decompose:
            try:
                subtasks = await self._decomposer.decompose(user_input)
                if len(subtasks) > 1:
                    plan_lines = [
                        "## Task Plan\n",
                        "The user's request has been broken into these subtasks:\n",
                    ]
                    for st in subtasks:
                        deps = st.get("depends_on", [])
                        dep_note = f" (after step(s) {', '.join(map(str, deps))})" if deps else ""
                        plan_lines.append(
                            f"- [ ] Step {st['id']}: {st['description']}{dep_note}"
                        )
                    plan_text = "\n".join(plan_lines)
                    augmented_input = f"{plan_text}\n\n---\n\nUser request: {user_input}"
            except Exception as exc:
                logger.warning("Task decomposition failed: %s", exc)

        initial_state = create_initial_state(
            augmented_input, session_id,
            prompt_mode=prompt_mode or self.settings.prompt_mode,
        )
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
        prompt_mode: str | None = None,
        decompose: bool = False,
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
            prompt_mode: Optional system prompt mode key. Defaults to settings.
            decompose: If True, use LLM to break the task into subtasks first.

        Yields:
            Streamed events from the agent graph execution.
        """
        # Optional task decomposition
        plan_text: str | None = None
        if decompose:
            yield {"type": "plan_start", "message": "Analyzing task..."}
            try:
                subtasks = await self._decomposer.decompose(user_input)
                if len(subtasks) > 1:
                    plan_lines = [
                        "## Task Plan",
                        "",
                        "The user's request has been broken into these subtasks:",
                        "",
                    ]
                    for st in subtasks:
                        deps = st.get("depends_on", [])
                        dep_note = f" (after step(s) {', '.join(map(str, deps))})" if deps else ""
                        plan_lines.append(
                            f"- [ ] Step {st['id']}: {st['description']}{dep_note}"
                        )
                    plan_text = "\n".join(plan_lines)
                    yield {"type": "plan", "content": plan_text}
            except Exception as exc:
                logger.warning("Task decomposition failed: %s", exc)

        augmented_input = user_input
        if plan_text:
            augmented_input = f"{plan_text}\n\n---\n\nUser request: {user_input}"

        initial_state = create_initial_state(
            augmented_input, session_id,
            prompt_mode=prompt_mode or self.settings.prompt_mode,
        )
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

                pending = event.get("pending_approval")
                if pending:
                    for pa in pending:
                        yield {
                            "type": "approval_required",
                            "tool_name": pa.get("name", "unknown"),
                            "arguments": pa.get("arguments", {}),
                        }

            yield {"type": "done"}

            # Persist messages to memory after completion
            if self.memory and final_state_for_memory:
                await self._save_to_memory(final_state_for_memory)

        except Exception as exc:
            logger.error("Agent graph execution failed: %s", exc)
            yield {"type": "error", "message": str(exc)}

    async def _save_to_memory(self, state: dict[str, Any]) -> None:
        """Extract messages from final state and persist to ConversationMemory.

        Also consolidates key learnings into the Loom long-term adapter if available.
        """
        messages = state.get("messages", [])
        user_content = ""
        assistant_content = ""

        if self.memory:
            for msg in messages:
                role, content = _extract_role_content(msg)
                if role in ("user", "assistant") and content:
                    existing = self.memory.get_history()
                    if not any(
                        _extract_role_content(m) == (role, content) for m in existing
                    ):
                        await self.memory.add_message(role, content)
                    if role == "user":
                        user_content = content
                    elif role == "assistant":
                        assistant_content = content

        # Auto-consolidate key facts into Loom for cross-session recall
        if self.loom and user_content and assistant_content:
            try:
                # Store as a concise fact for future context injection
                topic = user_content[:80]
                snippet = assistant_content[:500] if len(assistant_content) > 500 else assistant_content
                await self.loom.store(
                    key=f"conversation::{topic}",
                    value=snippet,
                    metadata={
                        "type": "conversation_snippet",
                        "user_query": user_content[:200],
                    },
                )
            except Exception as exc:
                logger.warning("Loom consolidation failed: %s", exc)
