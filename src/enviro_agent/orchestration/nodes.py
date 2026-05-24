"""LangGraph node implementations for the ReAct loop.

Nodes: think, act, decide, respond.
"""

import json
import logging
import re
from typing import Any

from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.cognition.thinking_router import ThinkingRouter
from enviro_agent.cognition.token_counter import should_compress
from enviro_agent.orchestration.state import AgentState
from enviro_agent.tools.registry import ToolRegistry
from enviro_agent.crosscutting.security import SecurityManager

logger = logging.getLogger(__name__)


ROLE_MAP: dict[str, str] = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "chatbot": "assistant",
}


def _validate_tool_message_ordering(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every tool message has a preceding assistant message with matching tool_calls.

    DeepSeek API strictly requires this. Orphaned tool messages are removed.
    Returns cleaned message list.
    """
    cleaned: list[dict[str, Any]] = []
    removed = 0
    for i, msg in enumerate(messages):
        if msg.get("role") == "tool":
            tc_id = msg.get("tool_call_id", "")
            # Search backwards in the CLEANED list for a matching assistant
            found = False
            for prev in reversed(cleaned):
                if prev.get("role") == "assistant" and prev.get("tool_calls"):
                    tc_ids = [tc.get("id", "") for tc in prev["tool_calls"]]
                    if tc_id in tc_ids:
                        found = True
                        break
            if found:
                cleaned.append(msg)
            else:
                removed += 1
                logger.warning(
                    "Removed orphaned tool message [%d] (tool_call_id=%s): "
                    "no preceding assistant with matching tool_calls.",
                    i, tc_id,
                )
        else:
            cleaned.append(msg)
    if removed:
        logger.warning("Removed %d orphaned tool messages from %d total.", removed, len(messages))
    return cleaned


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


def _sanitize_json(raw: str) -> str:
    """Fix common JSON issues in LLM-generated tool call arguments.

    Handles: literal control chars inside strings, truncation mid-string,
    trailing incomplete strings, and uneven braces.
    """
    if not raw or not raw.strip():
        return raw

    stripped = raw.strip()
    if not stripped.startswith("{"):
        return raw

    # 1. If truncated — close the JSON intelligently
    if not stripped.endswith("}"):
        # Try to find the last safe cut point
        # First try: last complete key:value before a clear break
        # Look for pattern: ,"key":"value" or ,"key":number
        last_good = max(
            stripped.rfind(',"'),
            stripped.rfind(",{"),
            stripped.rfind(",["),
            stripped.rfind(", "),
        )
        if last_good > 0:
            truncated = stripped[:last_good] + "}"
            if truncated.count("{") == truncated.count("}"):
                stripped = truncated
        else:
            # Fallback: close all open braces/strings
            inner = stripped.rstrip(",\n\r")
            # Close any open JSON string
            quote_count = inner.count('"') - inner.count('\\"')
            if quote_count % 2 == 1:
                inner += '"'
            brace_diff = inner.count("{") - inner.count("}")
            inner += "}" * max(brace_diff, 0)
            if inner.count("{") == inner.count("}"):
                stripped = inner

    return stripped


def _try_parse_json(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Try to parse JSON, falling back to repair strategies.

    Returns (parsed_dict, error_message). One of them will be non-None.
    """
    if not raw or not raw.strip():
        return None, "empty input"

    last_error: str | None = None

    # Attempt 1: direct parse
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as e1:
        last_error = str(e1)

    # Attempt 2: sanitize (close truncation, etc.) then fix strings
    try:
        sanitized = _sanitize_json(raw)
        fixed = _fix_json_strings(sanitized)
        return json.loads(fixed), None
    except (json.JSONDecodeError, ValueError) as e2:
        last_error = str(e2)

    # Attempt 3: fix strings on original raw (without sanitization)
    try:
        fixed = _fix_json_strings(raw)
        return json.loads(fixed), None
    except (json.JSONDecodeError, ValueError) as e3:
        last_error = str(e3)

    # Attempt 4: try to truncate to last valid position
    for cutoff in range(len(raw) - 1, max(len(raw) - 200, 0), -1):
        if raw[cutoff] in ("}", "]"):
            attempt = raw[: cutoff + 1]
            if attempt.count("{") == attempt.count("}") and attempt.count("[") == attempt.count("]"):
                try:
                    fixed = _fix_json_strings(attempt)
                    return json.loads(fixed), None
                except (json.JSONDecodeError, ValueError):
                    continue

    return None, last_error or "JSON parse failed after repair attempts"


def _fix_json_strings(raw: str) -> str:
    """Replace literal control characters inside JSON string values."""
    result: list[str] = []
    in_string = False
    escape_next = False
    i = 0
    while i < len(raw):
        ch = raw[i]
        if escape_next:
            result.append(ch)
            escape_next = False
        elif ch == "\\":
            result.append(ch)
            escape_next = True
        elif ch == '"':
            in_string = not in_string
            result.append(ch)
        elif in_string and ch in ("\n", "\r", "\t"):
            # Replace literal control chars with JSON escape sequences
            result.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch])
        else:
            result.append(ch)
        i += 1
    return "".join(result)


async def think_node(
    state: AgentState,
    client: DeepSeekClient,
    tool_registry: ToolRegistry,
    router: ThinkingRouter | None = None,
    summarizer: Any = None,
) -> dict[str, Any]:
    """Call the LLM and return either a text response or tool calls.

    Args:
        state: Current agent state.
        client: The DeepSeek API client.
        tool_registry: Registry for tool schema generation.
        router: Optional ThinkingRouter for fast/slow model dispatch.
        summarizer: Optional Summarizer for context compression.

    Returns:
        Partial state update with assistant message and optional tool_calls.
    """
    recent = _serialize_messages(state["messages"])

    # Auto-compress conversation if approaching context limit
    if summarizer and should_compress(recent):
        try:
            compressed = await summarizer.compress_history(recent, keep_last=8)
            logger.debug("Compressed %d messages to %d", len(recent), len(compressed))
            recent = compressed
        except Exception as exc:
            logger.warning("Context compression failed: %s", exc)

    # Inject system prompt if not present
    if not recent or recent[0].get("role") != "system":
        from enviro_agent.interface.prompts import get_prompt

        prompt_name = state.get("prompt_mode", "default")
        recent.insert(0, {"role": "system", "content": get_prompt(prompt_name)})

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

    # Validate and fix message ordering before API call (DeepSeek requires
    # every tool message to have a preceding assistant with matching tool_calls)
    recent = _validate_tool_message_ordering(recent)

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
        parsed_calls: list[dict[str, Any]] = []
        for tc in tool_calls_list:
            args = {}
            raw_args = tc.get("arguments", "")
            if raw_args:
                parsed, error = _try_parse_json(raw_args)
                if parsed is not None:
                    args = parsed
                else:
                    logger.warning(
                        "Failed to parse tool call args for '%s': %s. Raw: %.200s",
                        tc.get("name", "?"), error, raw_args,
                    )
                    args = {"_parse_error": str(error), "_raw": raw_args[:500]}

            parsed_calls.append({
                "id": tc.get("id", f"call_{len(parsed_calls)}"),
                "name": tc.get("name", ""),
                "args": args,
                "type": "tool_call",
            })

        # Embed tool_calls in LangChain format so LangGraph's add_messages
        # reducer properly creates an AIMessage with tool_calls attached.
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": full_content or None,
            "tool_calls": parsed_calls,
        }
        simple_calls = [{"id": tc["id"], "name": tc["name"], "arguments": tc["args"]} for tc in parsed_calls]
        return {
            "messages": [assistant_msg],
            "tool_calls": simple_calls,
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

    pending_approval = state.get("pending_approval") or []
    observations: list[str] = list(state.get("pending_observations") or [])
    newly_blocked: list[dict[str, Any]] = []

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

        # If think_node detected a JSON parse error, return it as feedback
        if isinstance(arguments, dict) and "_parse_error" in arguments:
            observations.append(
                f"[JSON Parse Error] The tool call arguments for '{name}' "
                f"contained invalid JSON: {arguments.get('_parse_error')}. "
                f"Raw: {arguments.get('_raw', '')[:200]}. "
                f"Please retry with properly escaped JSON. "
                f"Tip: when passing JSON inside JSON, double-escape inner quotes "
                f'or use single quotes for the outer string.'
            )
            continue

        if security.requires_approval(name, arguments):
            # Instead of silently blocking, add to pending approval queue.
            # The caller (Gradio UI / CLI) is responsible for presenting the
            # approval dialog and re-invoking with approved=True.
            newly_blocked.append({
                "id": tc.get("id", f"call_{len(newly_blocked)}"),
                "name": name,
                "arguments": arguments,
            })
            continue

        result = await tool_registry.execute(name, arguments)
        if result.success:
            observations.append(result.content)
        else:
            observations.append(f"[Error: {result.error}]")

    combined = "\n".join(observations) if observations else ""
    # Build one tool message per tool call (required for OpenAI tool-call matching)
    tool_messages: list[dict[str, Any]] = []
    for tc in tool_calls:
        tcid = tc.get("id", "tool")
        tool_messages.append({
            "role": "tool",
            "content": combined or "(no output)",
            "tool_call_id": tcid,
        })

    iteration = state.get("iteration_count", 0) + 1

    result: dict[str, Any] = {
        "observation": combined,
        "tool_calls": None,
        "messages": tool_messages,
        "iteration_count": iteration,
    }

    if newly_blocked:
        result["pending_approval"] = state.get("pending_approval", []) + newly_blocked
        result["pending_observations"] = observations

    return result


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


async def evaluate_node(
    state: AgentState,
    metacognition: Any = None,  # Metacognition instance injected via partial
) -> dict[str, Any]:
    """Run metacognitive evaluation on the last tool observation.

    If metacognition is available and the observation indicates failure,
    appends a repair suggestion to help the agent self-correct.

    Args:
        state: Current agent state.
        metacognition: Metacognition instance (optional).

    Returns:
        Partial state update with optional feedback appended to messages.
    """
    if metacognition is None:
        return {}

    observation = state.get("observation", "") or ""
    if not observation:
        return {}

    # Don't evaluate if there was no observation or it's a "no tool calls" message
    if observation == "No tool calls to execute.":
        return {}

    # Check for error indicators
    has_error = "[Error:" in observation or "[BLOCKED]" in observation
    if not has_error:
        return {}

    # Build a feedback message for the agent
    feedback_lines = [
        "",
        "[Metacognition] The previous tool execution encountered issues:",
        f"  {observation[:300]}",
        "  Suggestion: Check the error details and adjust your approach. "
        "Try an alternative tool or fix the arguments before retrying.",
    ]
    feedback = "\n".join(feedback_lines)

    return {
        "messages": [
            {"role": "system", "content": feedback}
        ],
    }


def respond_node(state: AgentState) -> dict[str, Any]:
    """Final node — the response is already in messages, just signal completion.

    Args:
        state: Current agent state.

    Returns:
        Empty update (response is already in messages history).
    """
    return {}
