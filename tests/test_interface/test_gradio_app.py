"""Tests for the Gradio app layer."""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest


class TestCreateDefaultRegistry:
    def test_registry_has_required_tools(self):
        from enviro_agent.config import Settings
        from enviro_agent.interface.gradio_app import _create_default_registry

        settings = Settings(workspace_root=".")
        registry = _create_default_registry(settings)
        names = registry.list_names()
        assert "read_file" in names
        assert "write_file" in names
        assert "list_dir" in names
        assert "bash" in names
        assert "python_exec" in names
        assert "web_search" in names

    def test_tools_use_workspace_root(self, temp_workspace):
        from enviro_agent.config import Settings
        from enviro_agent.interface.gradio_app import _create_default_registry

        settings = Settings(workspace_root=temp_workspace)
        registry = _create_default_registry(settings)
        read_tool = registry.get("read_file")
        assert read_tool._root == temp_workspace


class TestGradioAppMemory:
    def test_creates_new_memory_for_unknown_session(self):
        from enviro_agent.config import Settings
        from enviro_agent.interface.gradio_app import GradioApp

        settings = Settings(deepseek_api_key="test", workspace_root=".")
        app = GradioApp(settings)
        memory = app._get_or_create_memory("session-1")
        assert memory is not None
        assert "session-1" in app.sessions

    def test_returns_cached_memory_for_known_session(self):
        from enviro_agent.config import Settings
        from enviro_agent.interface.gradio_app import GradioApp

        settings = Settings(deepseek_api_key="test", workspace_root=".")
        app = GradioApp(settings)
        m1 = app._get_or_create_memory("s1")
        m2 = app._get_or_create_memory("s1")
        assert m1 is m2

    def test_different_sessions_have_different_memories(self):
        from enviro_agent.config import Settings
        from enviro_agent.interface.gradio_app import GradioApp

        settings = Settings(deepseek_api_key="test", workspace_root=".")
        app = GradioApp(settings)
        m1 = app._get_or_create_memory("a")
        m2 = app._get_or_create_memory("b")
        assert m1 is not m2


class TestGradioAppBuild:
    @pytest.fixture
    def settings(self):
        from enviro_agent.config import Settings
        return Settings(deepseek_api_key="test", workspace_root=".")

    def test_build_returns_blocks(self, settings):
        """build() should return a gradio Blocks instance without errors."""
        pytest.importorskip("gradio")
        import gradio as gr
        from enviro_agent.interface.gradio_app import GradioApp

        app = GradioApp(settings)
        blocks = app.build()
        assert isinstance(blocks, gr.Blocks)
