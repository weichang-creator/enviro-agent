"""Entry point for the Environmental Science Research Agent."""

import asyncio
import argparse
import sys

from enviro_agent.config import Settings
from enviro_agent.logging_config import setup_logging
from enviro_agent.cognition import DeepSeekClient


async def run_prompt(settings: Settings, prompt: str) -> None:
    """Execute a single prompt and stream the response."""
    client = DeepSeekClient(settings)
    messages = [{"role": "user", "content": prompt}]
    async for event in client.chat_stream(messages):
        if event["type"] == "token":
            print(event["content"], end="", flush=True)
        elif event["type"] == "done":
            print()
        elif event["type"] == "error":
            print(f"\n[Error: {event['message']}]", file=sys.stderr)


def run_gradio(settings: Settings) -> None:
    """Launch the Gradio chat UI."""
    from enviro_agent.interface import GradioApp

    app = GradioApp(settings=settings)
    app.launch()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Environmental Science Research Agent"
    )
    parser.add_argument(
        "--prompt", "-p", type=str, help="Single prompt mode"
    )
    parser.add_argument(
        "--ui", "-u", action="store_true", help="Launch Gradio UI"
    )
    parser.add_argument(
        "--port", type=int, default=7860, help="Port for Gradio UI (default: 7860)"
    )
    parser.add_argument(
        "--share", action="store_true", help="Create public Gradio sharing link"
    )
    args = parser.parse_args()

    settings = Settings()
    setup_logging(settings.log_level)

    if args.prompt:
        asyncio.run(run_prompt(settings, args.prompt))
    elif args.ui:
        run_gradio(settings)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
