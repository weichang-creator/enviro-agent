"""Gradio chat interface for the Environmental Science Research Agent."""

import asyncio
import logging
from typing import Any

import gradio as gr

from enviro_agent.config import Settings
from enviro_agent.cognition.client import DeepSeekClient
from enviro_agent.memory.conversation import ConversationMemory
from enviro_agent.memory.loom_adapter import LoomMemoryAdapter
from enviro_agent.orchestration.graph import AgentGraph
from enviro_agent.tools.registry import ToolRegistry
from enviro_agent.tools.builtin.bash_exec import BashTool
from enviro_agent.tools.builtin.doi_search import DOISearchTool
from enviro_agent.tools.builtin.env_data_parser import EnvDataParserTool
from enviro_agent.tools.builtin.env_models import EnvModelsTool
from enviro_agent.tools.builtin.env_datasets import EnvDatasetsTool
from enviro_agent.tools.builtin.file_info import FileInfoTool
from enviro_agent.tools.builtin.html_render import HTMLRenderTool
from enviro_agent.tools.builtin.math_model import MathModelTool
from enviro_agent.tools.builtin.ml_pipeline import MLPipelineTool
from enviro_agent.tools.builtin.file_ops import (
    ListDirTool,
    ReadFileTool,
    WriteFileTool,
)
from enviro_agent.tools.builtin.python_exec import PythonExecTool
from enviro_agent.tools.builtin.search_ops import GlobTool, GrepTool
from enviro_agent.tools.builtin.unit_converter import UnitConverterTool
from enviro_agent.tools.builtin.web_fetch import WebFetchTool
from enviro_agent.tools.builtin.web_search import WebSearchTool
from enviro_agent.tools.builtin.cli_anything_bridge import CLIAnythingBridge
from enviro_agent.tools.builtin.pfas_qsar import PFASQSARTool
from enviro_agent.tools.builtin.multi_endpoint_qsar import MultiEndpointQSARTool
from enviro_agent.tools.builtin.interpretability_engine import InterpretabilityEngine
from enviro_agent.tools.builtin.dynamic_kg import DynamicKGTool
from enviro_agent.tools.builtin.molecular_generation import MolecularGenerationTool
from enviro_agent.tools.builtin.md_docking import MDDockingTool
from enviro_agent.tools.builtin.active_learning import ActiveLearningTool
from enviro_agent.tools.builtin.oecd_validation import OECDValidationTool

logger = logging.getLogger(__name__)


def _create_default_registry(settings: Settings) -> ToolRegistry:
    registry = ToolRegistry()
    root = settings.workspace_root
    registry.register(ReadFileTool(workspace_root=root))
    registry.register(WriteFileTool(workspace_root=root))
    registry.register(ListDirTool(workspace_root=root))
    registry.register(BashTool(workspace_root=root))
    registry.register(PythonExecTool())
    registry.register(WebSearchTool())
    registry.register(WebFetchTool())
    registry.register(GrepTool(workspace_root=root))
    registry.register(GlobTool(workspace_root=root))
    registry.register(FileInfoTool(workspace_root=root))
    registry.register(EnvDataParserTool(workspace_root=root))
    registry.register(UnitConverterTool())
    registry.register(DOISearchTool())
    registry.register(MathModelTool())
    registry.register(EnvModelsTool())
    registry.register(EnvDatasetsTool())
    registry.register(MLPipelineTool())
    registry.register(HTMLRenderTool())
    registry.register(CLIAnythingBridge())
    registry.register(PFASQSARTool())
    registry.register(MultiEndpointQSARTool())
    registry.register(InterpretabilityEngine())
    registry.register(DynamicKGTool())
    registry.register(MolecularGenerationTool())
    registry.register(MDDockingTool())
    registry.register(ActiveLearningTool())
    registry.register(OECDValidationTool())
    return registry


class GradioApp:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.registry = _create_default_registry(self.settings)
        self.sessions: dict[str, ConversationMemory] = {}
        self.loom = LoomMemoryAdapter(
            storage_path=".enviro_agent/loom_memory.json"
        )
        self._cancel_event = asyncio.Event()

    def _get_or_create_memory(self, session_id: str) -> ConversationMemory:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationMemory(
                window_size=self.settings.conversation_window_size,
                persistence_path=".enviro_agent/conversation.json",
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

        # --- Cross-session memory injection ---
        # Search long-term Loom memory for relevant past context
        augmented_message = message
        try:
            loom_results = await self.loom.search(message, top_k=3)
            if loom_results:
                context_lines = [
                    "\n\n[Relevant context from previous sessions:]",
                    *(f"- {r.value}" for r in loom_results),
                    "\nUse this context if it helps answer the user's question.\n",
                ]
                augmented_message = message + "\n".join(context_lines)
        except Exception as exc:
            logger.warning("Loom memory search failed: %s", exc)

        client = DeepSeekClient(self.settings)
        graph = AgentGraph(
            client=client,
            tool_registry=self.registry,
            settings=self.settings,
            memory=memory,
        )
        # Pass the loom adapter so the graph can persist learnings
        graph.loom = self.loom

        history.append({"role": "user", "content": message})
        assistant_content = ""

        self._cancel_event.clear()

        try:
            async for event in graph.run_stream(message, session_id=session_id):
                if self._cancel_event.is_set():
                    assistant_content += "\n\n**[Stopped by user]**"
                    break

                if event["type"] == "token":
                    assistant_content += event["content"]
                    updated = list(history)
                    updated.append({"role": "assistant", "content": assistant_content})
                    yield updated

                elif event["type"] == "tool_start":
                    tool_name = event.get("name", "unknown")
                    assistant_content += f"\n\n> Calling tool: `{tool_name}`...\n\n"

                elif event["type"] == "plan":
                    plan = event.get("content", "")
                    assistant_content += f"{plan}\n\n"

                elif event["type"] == "tool_end":
                    tool_content = event.get("content", "")
                    if len(tool_content) > 500:
                        tool_content = tool_content[:500] + "..."
                    assistant_content += f"```\n{tool_content}\n```\n"

                elif event["type"] == "approval_required":
                    tool_name = event.get("tool_name", "unknown")
                    args_preview = str(event.get("arguments", {}))[:200]
                    assistant_content += (
                        f"\n\n> [!] Approval required: `{tool_name}`\n"
                        f"> Arguments: `{args_preview}`\n"
                        f"> This operation was blocked pending review.\n\n"
                    )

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
                "Powered by DeepSeek · Tools: file ops, bash, code execution, QSAR, HTML rendering"
            )

            chatbot = gr.Chatbot(height=500)

            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Type your question here...",
                    scale=8,
                    container=False,
                )
                send_btn = gr.Button("Send", scale=1, variant="primary")
                stop_btn = gr.Button("Stop", scale=1, variant="stop")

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

            def _on_stop():
                self._cancel_event.set()

            msg.submit(_on_submit, [msg, chatbot], [chatbot, msg])
            send_btn.click(_on_submit, [msg, chatbot], [chatbot, msg])
            stop_btn.click(_on_stop, None, None)

        return app

    def launch(
        self,
        server_name: str = "127.0.0.1",
        server_port: int = 7860,
        share: bool = False,
    ) -> None:
        app = self.build()
        try:
            app.launch(
                server_name=server_name,
                server_port=server_port,
                share=share,
                theme=gr.themes.Soft(),
            )
        except ValueError as exc:
            if "localhost is not accessible" in str(exc):
                # Windows may block httpx localhost probe despite server
                # actually working. Retry with share=True as fallback.
                print(
                    "Localhost accessibility check failed (likely Windows firewall). "
                    "Retrying with share=True for a public tunnel, or try "
                    "http://localhost:{port} directly."
                )
                app.launch(
                    server_name=server_name,
                    server_port=server_port,
                    share=True,
                    theme=gr.themes.Soft(),
                )
            else:
                raise
