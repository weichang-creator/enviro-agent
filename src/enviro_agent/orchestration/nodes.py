"""LangGraph node implementations for the ReAct loop.

Nodes: think, act, decide, respond.
"""

import json
import logging
from typing import Any

from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.cognition.thinking_router import ThinkingRouter
from enviro_agent.orchestration.state import AgentState
from enviro_agent.tools.registry import ToolRegistry
from enviro_agent.crosscutting.security import SecurityManager

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an Environmental Science Research Agent. You help researchers and \
scientists with environmental data analysis, literature review, modeling, \
and experiment design.

## Guidelines
- Use tools to read files, list directories, and run shell commands when needed.
- Think step by step before acting.
- When given a complex task, break it down and tackle one part at a time.
- Cite sources and explain your reasoning.
- If a tool fails, try an alternative approach.
- Write code (Python, R) when computation is needed.

## Safety
- Never execute destructive shell commands.
- Stay within the workspace directory.
- Respect data privacy.
"""


ROLE_MAP: dict[str, str] = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "chatbot": "assistant",
}


def _convert_lc_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert LangChain tool_call dicts to OpenAI format.

    LangChain uses: {name, args: dict, id, type: "tool_call"}
    OpenAI expects: {id, type: "function", function: {name, arguments: json_string}}
    """
    openai_calls: list[dict[str, Any]] = []
    for tc in tool_calls:
        args = tc.get("args", {})
        openai_calls.append({
            "id": tc.get("id", ""),
            "type": "function",
            "function": {
                "name": tc.get("name", ""),
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })
    return openai_calls


def _serialize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize LangGraph messages to OpenAI-compatible dicts.

    LangChain message objects use 'type' (human/ai/system/tool) instead of
    'role' (user/assistant/system/tool). This function converts them.
    Also converts LangChain tool_call format to OpenAI format.
    """
    result: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, dict):
            # Already a dict — ensure it has 'role'
            if "role" not in msg and "type" in msg:
                msg = dict(msg)
                msg["role"] = ROLE_MAP.get(msg.pop("type", ""), "user")
            # Convert tool_calls from LC format to OpenAI format if present
            if "tool_calls" in msg and isinstance(msg["tool_calls"], list):
                tcs = msg["tool_calls"]
                if tcs and tcs[0].get("type") == "tool_call":
                    msg["tool_calls"] = _convert_lc_tool_calls(tcs)
            result.append(msg)
        elif hasattr(msg, "model_dump"):
            dumped = msg.model_dump()
            lc_type = dumped.pop("type", "user")
            role = ROLE_MAP.get(lc_type, "user")
            clean: dict[str, Any] = {"role": role, "content": dumped.pop("content", "")}
            # Preserve tool_call_id for tool messages
            if "tool_call_id" in dumped:
                clean["tool_call_id"] = dumped.pop("tool_call_id")
            # Convert and preserve tool_calls on assistant messages
            if "tool_calls" in dumped and dumped["tool_calls"]:
                clean["tool_calls"] = _convert_lc_tool_calls(dumped.pop("tool_calls"))
            result.append(clean)
        elif hasattr(msg, "dict"):
            dumped = msg.dict()
            lc_type = dumped.pop("type", "user")
            role = ROLE_MAP.get(lc_type, "user")
            result.append({"role": role, "content": dumped.pop("content", "")})
        else:
            result.append({"role": "user", "content": str(msg)})
    return result


async def think_node(
    state: AgentState,
    client: DeepSeekClient,
    tool_registry: ToolRegistry,
    router: ThinkingRouter | None = None,
) -> dict[str, Any]:
    """Call the LLM and return either a text response or tool calls.

    Args:
        state: Current agent state.
        client: The DeepSeek API client.
        tool_registry: Registry for tool schema generation.
        router: Optional ThinkingRouter for fast/slow model dispatch.

    Returns:
        Partial state update with assistant message and optional tool_calls.
    """
    recent = _serialize_messages(state["messages"])

    # Inject system prompt if not present
    if not recent or recent[0].get("role") != "system":
        recent.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

    # Select model via thinking router
    model: str | None = None
    if router:
        # Classify based on the last user message
        user_query = ""
        for msg in reversed(recent):
            if msg.get("role") == "user":
                user_query = msg.get("content", "")
                break
        if user_query:
            model = router.classify(user_query)
            logger.debug("ThinkingRouter selected model: %s", model)

    tools = tool_registry.get_schema_list() if tool_registry.list_names() else None

    full_content = ""
    tool_calls_accumulated: dict[int, dict[str, Any]] = {}

    async for event in client.chat_stream(recent, tools=tools, model=model):
        if event["type"] == "token":
            full_content += event["content"]
        elif event["type"] == "tool_call":
            idx = event.get("index", len(tool_calls_accumulated))
            if idx not in tool_calls_accumulated:
                tool_calls_accumulated[idx] = {
                    "id": event.get("id", f"call_{idx}"),
                    "name": event["name"],
                    "arguments": "",
                }
            tool_calls_accumulated[idx]["arguments"] += event["arguments"]
        elif event["type"] == "error":
            return {
                "messages": [
                    {"role": "assistant", "content": f"[Error: {event['message']}]"}
                ],
            }

    if tool_calls_accumulated:
        tool_calls_list = list(tool_calls_accumulated.values())
        # Embed tool_calls inside the assistant message so LangGraph preserves them
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": full_content or None,
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                    },
                }
                for tc in tool_calls_list
            ],
        }
        return {
            "messages": [assistant_msg],
            "tool_calls": tool_calls_list,
        }

    return {
        "messages": [
            {"role": "assistant", "content": full_content}
        ],
        "tool_calls": None,
    }


async def act_node(
    state: AgentState,
    tool_registry: ToolRegistry,
    security: SecurityManager,
) -> dict[str, Any]:
    """Execute pending tool calls and capture observations.

    Args:
        state: Current agent state.
        tool_registry: Registry to dispatch tool executions.
        security: Security manager for grading operations.

    Returns:
        Partial state update with observation appended to messages.
    """
    tool_calls = state.get("tool_calls") or []
    if not tool_calls:
        return {"observation": "No tool calls to execute."}

    observations: list[str] = []
    for tc in tool_calls:
        name = tc.get("name", "")
        raw_args = tc.get("arguments", "{}")

        if isinstance(raw_args, str):
            try:
                arguments = json.loads(raw_args)
            except json.JSONDecodeError:
                arguments = {}
        else:
            arguments = raw_args

        if security.requires_approval(name, arguments):
            observations.append(f"[BLOCKED] Operation '{name}' requires user approval.")
            continue

        result = await tool_registry.execute(name, arguments)
        if result.success:
            observations.append(result.content)
        else:
            observations.append(f"[Error: {result.error}]")

    combined = "\n".join(observations)
    # Build one tool message per tool call (required for OpenAI tool-call matching)
    tool_messages: list[dict[str, Any]] = []
    for tc in tool_calls:
        tcid = tc.get("id", "tool")
        tool_messages.append({
            "role": "tool",
            "content": combined,
            "tool_call_id": tcid,
        })

    return {
        "observation": combined,
        "tool_calls": None,  # Clear tool calls to prevent infinite loop
        "messages": tool_messages,
    }


def decide_node(state: AgentState, max_iterations: int = 15) -> str:
    """Conditional edge: route to 'act' if there are pending tool calls, else 'respond'.

    Args:
        state: Current agent state.
        max_iterations: Safety cap on ReAct loop iterations.

    Returns:
        Next node name: 'act' or 'respond'.
    """
    iteration = state.get("iteration_count", 0)
    if iteration >= max_iterations:
        logger.warning(
            "ReAct loop exceeded max iterations (%d). Forcing respond.", max_iterations
        )
        return "respond"

    if state.get("tool_calls"):
        return "act"
    return "respond"


def respond_node(state: AgentState) -> dict[str, Any]:
    """Final node — the response is already in messages, just signal completion.

    Args:
        state: Current agent state.

    Returns:
        Empty update (response is already in messages history).
    """
    return {}
