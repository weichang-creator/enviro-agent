"""Entry point for the Environmental Science Research Agent."""

import argparse
import asyncio
import sys

from enviro_agent.config import Settings
from enviro_agent.interface.prompts import PROMPTS
from enviro_agent.logging_config import setup_logging


async def run_query(
    settings: Settings,
    query: str,
    mode: str = "default",
    session_id: str | None = None,
    decompose: bool = False,
) -> None:
    """Execute a single query through the full agent graph and stream the response."""
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    from enviro_agent.cognition.client import DeepSeekClient
    from enviro_agent.interface.gradio_app import _create_default_registry
    from enviro_agent.orchestration.graph import AgentGraph

    client = DeepSeekClient(settings)
    registry = _create_default_registry(settings)
    graph = AgentGraph(client=client, settings=settings, tool_registry=registry)

    async for event in graph.run_stream(
        query,
        session_id=session_id,
        prompt_mode=mode,
        decompose=decompose,
    ):
        _print_event(event)


def _print_event(event: dict) -> None:
    """Print a single stream event to the terminal."""
    if event["type"] == "plan":
        print(f"\n{event['content']}\n")
    elif event["type"] == "plan_start":
        print(f"\n[{event.get('message', 'Planning...')}]", flush=True)
    elif event["type"] == "token":
        print(event["content"], end="", flush=True)
    elif event["type"] == "tool_start":
        name = event.get("name", "unknown")
        print(f"\n> Calling tool: {name}...", flush=True)
    elif event["type"] == "tool_end":
        name = event.get("name", "")
        content = event.get("content", "")
        if name == "html_render":
            # Show a prominent notification for HTML rendering
            first_line = content.split("\n")[0] if content else ""
            print(f"\n[HTML] {first_line}", flush=True)
        else:
            if len(content) > 500:
                content = content[:500] + "..."
            print(f"\n```\n{content}\n```", flush=True)
    elif event["type"] == "done":
        print()
    elif event["type"] == "error":
        print(f"\n[Error: {event['message']}]", file=sys.stderr)


async def run_chat(settings: Settings, mode: str = "default", decompose: bool = False) -> None:
    """Interactive terminal chat session — like talking to Claude in the CLI."""
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    from enviro_agent.cognition.client import DeepSeekClient
    from enviro_agent.interface.gradio_app import _create_default_registry
    from enviro_agent.orchestration.graph import AgentGraph

    client = DeepSeekClient(settings)
    registry = _create_default_registry(settings)
    graph = AgentGraph(client=client, settings=settings, tool_registry=registry)

    mode_names = {"default": "通用", "data_analysis": "数据分析", "literature_review": "文献综述", "coding": "编程建模"}
    mode_label = mode_names.get(mode, mode)

    print(f"Environmental Science Research Agent")
    print(f"模式: {mode_label}  |  输入 /help 查看命令  |  输入 /quit 退出")
    print(f"模型: {settings.deepseek_model}")
    print("-" * 50)

    session_id = f"chat_{id(client)}"
    turn = 0

    while True:
        try:
            user_input = input(f"\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        # Slash commands
        if user_input.startswith("/"):
            cmd, _, arg = user_input[1:].strip().partition(" ")
            cmd = cmd.lower()
            if cmd in ("quit", "exit", "q"):
                print("再见！")
                break
            elif cmd == "help":
                print("命令:")
                print("  /quit, /exit  退出")
                print("  /clear        清屏")
                print("  /plan         切换任务分解模式（当前: {0}）".format("开" if decompose else "关"))
                print("  /mode <name>  切换模式: default, data_analysis, literature_review, coding")
                print("  /tools        列出可用工具")
                continue
            elif cmd == "clear":
                print("\033[2J\033[H", end="")
                continue
            elif cmd == "plan":
                decompose = not decompose
                print(f"任务分解: {'开' if decompose else '关'}")
                continue
            elif cmd == "mode":
                from enviro_agent.interface.prompts import PROMPTS
                if arg in PROMPTS:
                    mode = arg
                    print(f"已切换到模式: {arg}")
                else:
                    print(f"可用模式: {', '.join(PROMPTS.keys())}")
                continue
            elif cmd == "tools":
                from enviro_agent.interface.gradio_app import _create_default_registry
                registry = _create_default_registry(settings)
                for name in sorted(registry.list_names()):
                    tool = registry.get(name)
                    if tool:
                        print(f"  {name} — {tool.description[:80]}...")
                continue
            else:
                print(f"未知命令: /{cmd}。输入 /help 查看可用命令。")
                continue

        # Send to agent
        turn += 1
        print(f"\nAgent> ", end="", flush=True)

        tool_count = 0
        async for event in graph.run_stream(
            user_input,
            session_id=f"{session_id}_turn{turn}",
            prompt_mode=mode,
            decompose=decompose,
        ):
            if event["type"] == "done":
                if tool_count:
                    print(f"\n--- 本轮使用了 {tool_count} 个工具 ---")
            elif event["type"] == "tool_start":
                tool_count += 1
            _print_event(event)


def run_ui(settings: Settings, port: int = 7860, share: bool = False) -> None:
    """Launch the Gradio chat UI."""
    from enviro_agent.interface.gradio_app import GradioApp

    app = GradioApp(settings=settings)
    app.launch(server_port=port, share=share)


def _mode_choices() -> str:
    """Format the available prompt modes for help text."""
    modes = ", ".join(PROMPTS.keys())
    return f"Prompt mode. Choices: {modes} (default: default)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Environmental Science Research Agent — powered by DeepSeek",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m enviro_agent.main --ui\n"
            "  python -m enviro_agent.main -q \"Analyze air quality trends\"\n"
            "  python -m enviro_agent.main -q \"Process this dataset\" -m data_analysis -d\n"
            "  python -m enviro_agent.main --ui --port 8080 --share\n"
        ),
    )

    # ---- UI mode ----
    ui_group = parser.add_argument_group("UI mode")
    ui_group.add_argument(
        "--chat", "-c", action="store_true",
        help="Start an interactive terminal chat session (REPL)",
    )
    ui_group.add_argument(
        "--ui", "-u", action="store_true",
        help="Launch the Gradio web interface",
    )
    ui_group.add_argument(
        "--port", type=int, default=7860,
        help="Gradio server port (default: 7860)",
    )
    ui_group.add_argument(
        "--share", action="store_true",
        help="Create a public sharing link",
    )

    # ---- Query mode ----
    q_group = parser.add_argument_group("Query mode")
    q_group.add_argument(
        "--query", "-q", type=str, metavar="TEXT",
        help="Execute a single query and print the response",
    )
    q_group.add_argument(
        "--mode", "-m", type=str, default="default", metavar="MODE",
        help=_mode_choices(),
    )
    q_group.add_argument(
        "--session", "-s", type=str, default=None, metavar="ID",
        help="Session ID for conversation continuity",
    )
    q_group.add_argument(
        "--decompose", "-d", action="store_true",
        help="Enable LLM task decomposition for complex queries",
    )

    args = parser.parse_args()
    settings = Settings()
    setup_logging(settings.log_level)

    if args.query:
        asyncio.run(run_query(
            settings, args.query,
            mode=args.mode,
            session_id=args.session,
            decompose=args.decompose,
        ))
    elif args.chat:
        asyncio.run(run_chat(settings, mode=args.mode, decompose=args.decompose))
    elif args.ui:
        run_ui(settings, port=args.port, share=args.share)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
