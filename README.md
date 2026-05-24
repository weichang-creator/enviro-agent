# Enviro-Agent

AI-powered multi-agent platform for interactive environmental QSAR modelling and scientific visualisation.

## Quick Start (2 minutes)

```bash
# 1. Clone
git clone <repo-url>
cd enviro-agent

# 2. Install
pip install -e ".[full]"

# 3. Configure
cp .env.example .env
# Edit .env — add your DeepSeek API key (get one at https://platform.deepseek.com)

# 4. Verify
python quick_start.py
```

If `quick_start.py` prints "All checks passed", the agent is ready.

```bash
# Launch the Gradio UI
python -m enviro_agent.main ui
# Or run a single query
python -m enviro_agent.main run "Predict the toxicity of PFOA"
```

## Requirements

| Requirement | Version |
|---|---|
| Python | >= 3.11 |
| pip | >= 23.0 |
| Docker | Optional, for sandboxed code execution |

## Dependencies

| Category | Packages |
|---|---|
| Core agent | openai, pydantic, langgraph, gradio |
| Scientific | numpy, scikit-learn, shap, mapie, networkx |
| Cheminformatics | rdkit (optional: `pip install enviro-agent[cheminformatics]`) |
| Sandbox | docker (optional: `pip install enviro-agent[sandbox]`) |

## Project Structure

```
src/enviro_agent/
├── interface/          # Gradio UI, prompts
├── orchestration/      # LangGraph ReAct loop, nodes, state, task decomposer
├── cognition/          # DeepSeek API client, thinking router, token counter
├── memory/             # Conversation memory, Loom long-term memory, summarizer
├── tools/
│   ├── builtin/        # 22 built-in tools (QSAR, MCP, file ops, search, etc.)
│   ├── mcp_gateway.py  # MCP protocol gateway for external tool discovery
│   ├── registry.py     # Tool registry
│   └── base.py         # Base tool interface
├── crosscutting/       # Security, metacognition, audit logging
├── resources/          # Docker sandbox, git context, code parser
├── bridge/             # External service bridges
├── config.py           # pydantic-settings configuration
└── main.py             # CLI entry point

tests/                  # 337 tests across all modules
```

## Configuration (.env)

| Variable | Description | Default |
|---|---|---|
| DEEPSEEK_API_KEY | DeepSeek API key (required) | — |
| DEEPSEEK_BASE_URL | API base URL | https://api.deepseek.com/v1 |
| DEEPSEEK_MODEL | Default chat model | deepseek-chat |
| DEEPSEEK_REASONER_MODEL | Chain-of-thought reasoner | deepseek-reasoner |

## Testing

```bash
pytest tests/ -v          # Full suite (337 tests)
pytest tests/ -v -k qsar  # QSAR-related tests only
```

## License

MIT License.
