"""Agent state definitions for the LangGraph ReAct loop."""

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State carried through each node of the ReAct graph.

    Attributes:
        messages: Full conversation history with system + user + assistant + tool messages.
        iteration_count: Safety counter to cap the ReAct loop.
        tool_calls: Pending tool calls from the last think step (if any).
        observation: Result from the last tool execution.
        session_id: Unique session identifier.
    """

    messages: Annotated[list[dict[str, Any]], add_messages]
    iteration_count: int
    tool_calls: list[dict[str, Any]] | None
    observation: str | None
    session_id: str


def create_initial_state(
    user_input: str,
    session_id: str | None = None,
) -> AgentState:
    """Build the starting state for a new agent run.

    Args:
        user_input: The user's message.
        session_id: Optional session identifier.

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
    )
