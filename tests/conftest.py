"""Shared test fixtures."""

import os
import tempfile
from pathlib import Path

import pytest

from enviro_agent.config import Settings


@pytest.fixture
def temp_workspace() -> str:
    """Create a temporary workspace directory for testing tools."""
    with tempfile.TemporaryDirectory() as tmp:
        yield tmp


@pytest.fixture
def settings() -> Settings:
    """Provide Settings with test-default values."""
    return Settings(
        deepseek_api_key="test-key",
        workspace_root=".",
    )
