"""Agent state definitions for the LangGraph ReAct loop."""

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State carried through each node of the ReAct graph.

    Attributes:
        messages: Full conversation history.
        iteration_count: Safety counter to cap the ReAct loop.
        tool_calls: Pending tool calls from the last think step (if any).
        observation: Result from the last tool execution.
        session_id: Unique session identifier.
        prompt_mode: System prompt mode key.
        pending_approval: Tool calls awaiting user approval before execution.
        pending_observations: Observations accumulated while waiting for approval.
    """

    messages: Annotated[list[dict[str, Any]], add_messages]
    iteration_count: int
    tool_calls: list[dict[str, Any]] | None
    observation: str | None
    session_id: str
    prompt_mode: str
    pending_approval: list[dict[str, Any]] | None
    pending_observations: list[str] | None


def create_initial_state(
    user_input: str,
    session_id: str | None = None,
    prompt_mode: str = "default",
) -> AgentState:
    """Build the starting state for a new agent run.

    Args:
        user_input: The user's message.
        session_id: Optional session identifier.
        prompt_mode: System prompt mode key ('default', 'data_analysis', etc.).

    Returns:
        Fully initialized AgentState.
    """
    import uuid

    return AgentState(
        messages=[{"role": "user", "content": user_input}],
        iteration_count=0,
        tool_calls=None,
        observation=None,
        session_id=session_id or str(uuid.uuid4())[:8],
        prompt_mode=prompt_mode,
        pending_approval=None,
        pending_observations=None,
    )
