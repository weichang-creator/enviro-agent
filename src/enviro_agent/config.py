"""Application configuration via pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from .env / environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- DeepSeek API ----
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    deepseek_reasoner_model: str = "deepseek-reasoner"

    # ---- Agent behavior ----
    max_iterations: int = 15
    max_tokens_per_turn: int = 4096
    conversation_window_size: int = 20
    stream_output: bool = True
    prompt_mode: str = "default"

    # ---- Security ----
    workspace_root: str = "."
    auto_approve_safe_ops: bool = True
    # Default: auto-approve moderate tools. Only truly dangerous commands
    # (rm -rf, sudo, chmod, etc.) require explicit user approval.
    require_approval_moderate: bool = False

    # ---- Logging ----
    log_level: str = "INFO"
    audit_log_path: str = ".enviro_agent/audit.log"

    # ---- Memory ----
    memory_backend: str = "conversation"
    loom_api_url: str = ""

    # ---- Docker (future) ----
    docker_image: str = "python:3.11-slim"
    sandbox_timeout: int = 30
    sandbox_memory_limit: str = "512m"

    # ---- MCP (future) ----
    mcp_servers: list[str] = []
