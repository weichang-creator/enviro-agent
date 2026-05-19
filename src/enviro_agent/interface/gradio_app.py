"""Gradio chat interface for the Environmental Science Research Agent."""

import logging
from typing import Any

import gradio as gr

from enviro_agent.config import Settings
from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.memory.conversation import ConversationMemory
from enviro_agent.orchestration.graph import AgentGraph
from enviro_agent.tools.registry import ToolRegistry
from enviro_agent.tools.builtin.file_ops import (
    ReadFileTool,
    WriteFileTool,
    ListDirTool,
)
from enviro_agent.tools.builtin.bash_exec import BashTool

logger = logging.getLogger(__name__)


def _create_default_registry(settings: Settings) -> ToolRegistry:
    registry = ToolRegistry()
    root = settings.workspace_root
    registry.register(ReadFileTool(workspace_root=root))
    registry.register(WriteFileTool(workspace_root=root))
    registry.register(ListDirTool(workspace_root=root))
    registry.register(BashTool(workspace_root=root))
    return registry


class GradioApp:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.registry = _create_default_registry(self.settings)
        self.sessions: dict[str, ConversationMemory] = {}

    def _get_or_create_memory(self, session_id: str) -> ConversationMemory:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationMemory(
                window_size=self.settings.conversation_window_size
            )
        return self.sessions[session_id]

    async def _handle_message(
        self,
        message: str,
        history: list[dict[str, str]],
    ) -> Any:
        if not message.strip():
            yield history
            return

        if not self.settings.deepseek_api_key:
            history.append({
                "role": "assistant",
                "content": (
                    "**Configuration needed**\n\n"
                    "Set `DEEPSEEK_API_KEY` in your `.env` file."
                ),
            })
            yield history
            return

        session_id = "default"
        memory = self._get_or_create_memory(session_id)

        client = DeepSeekClient(self.settings)
        graph = AgentGraph(
            client=client,
            tool_registry=self.registry,
            settings=self.settings,
            memory=memory,
        )

        history.append({"role": "user", "content": message})
        assistant_content = ""

        try:
            async for event in graph.run_stream(message, session_id=session_id):
                if event["type"] == "token":
                    assistant_content += event["content"]
                    updated = list(history)
                    updated.append({"role": "assistant", "content": assistant_content})
                    yield updated

                elif event["type"] == "tool_start":
                    tool_name = event.get("name", "unknown")
                    assistant_content += f"\n\n> Calling tool: `{tool_name}`...\n\n"

                elif event["type"] == "tool_end":
                    tool_content = event.get("content", "")
                    if len(tool_content) > 500:
                        tool_content = tool_content[:500] + "..."
                    assistant_content += f"```\n{tool_content}\n```\n"

                elif event["type"] == "error":
                    assistant_content += f"\n\n**Error:** {event['message']}"

        except Exception as exc:
            logger.exception("Agent execution failed")
            assistant_content += f"\n\n**Internal error:** {exc}"

        history.append({"role": "assistant", "content": assistant_content})
        yield history

    def build(self) -> gr.Blocks:
        with gr.Blocks(title="Environmental Science Research Agent") as app:
            gr.Markdown(
                "# Environmental Science Research Agent\n"
                "Powered by DeepSeek · Tools: file ops, bash, code execution"
            )

            chatbot = gr.Chatbot(height=500)

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Type your question here...",
                    scale=8,
                    container=False,
                )
                send_btn = gr.Button("Send", scale=1, variant="primary")

            gr.Examples(
                examples=[
                    "Analyze the air quality trends in Beijing from 2020 to 2024.",
                    "Explain the carbon cycle and its role in climate change.",
                    "Write a Python script to calculate NDVI from satellite data.",
                    "What are the main sources of microplastics in ocean ecosystems?",
                ],
                inputs=msg,
            )

            async def _on_submit(message: str, history: list[dict[str, str]]):
                history = history or []
                async for updated in self._handle_message(message, history):
                    yield updated, ""  # Clear the textbox

            msg.submit(_on_submit, [msg, chatbot], [chatbot, msg])
            send_btn.click(_on_submit, [msg, chatbot], [chatbot, msg])

        return app

    def launch(
        self,
        server_name: str = "127.0.0.1",
        server_port: int = 7860,
        share: bool = False,
    ) -> None:
        app = self.build()
        app.launch(
            server_name=server_name,
            server_port=server_port,
            share=share,
            theme=gr.themes.Soft(),
        )
