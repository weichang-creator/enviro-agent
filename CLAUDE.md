# CLAUDE.md
## 项目概述
构建一个功能齐全的环境学科研智能体，类似于 Claude Code 但专注于环境科学领域。该智能体以 DeepSeek 大模型为大脑，具备长期记忆、动态工具调用、安全沙箱、元认知自修复等核心能力。

## 技术栈
- **语言**：使用现有python版本
- **包管理**：Poetry (首选) 或 pip
- **LLM 接口**：`openai` Python 库调用 DeepSeek API (模型 `deepseek-chat` 或 `deepseek-reasoner`)
- **编排框架**：LangGraph (构建有状态的 ReAct 循环图)
- **记忆系统**：
  - 短期/会话：LangGraph 内置 `MemorySaver` 或简单对话历史
  - 长期结构化记忆：`Loom Memory` (自进化认知系统)
- **工具协议**：MCP (Model Context Protocol)，使用 `mcp` Python SDK
- **交互层**：先用 `Gradio` 快速原型，后续可扩展为 CLI 或 VS Code 插件
- **安全沙箱**：Docker SDK for Python
- **环境感知**：`GitPython` 用于项目上下文，`tree-sitter` 用于代码理解
- **测试**：`pytest` + `pytest-asyncio` + `pytest-mock`
- **代码质量**：`mypy` (类型检查), `ruff` (格式化和 linting)
- **CI/CD**：GitHub Actions

## 架构分层（六层模型）
项目采用严格的分层架构，层间通过抽象接口通信，遵循 SOLID 原则。

1. **交互层 (Interface)**：用户界面，负责流式输出、文件引用、历史管理。
2. **编排层 (Orchestration)**：核心 ReAct 循环，使用 LangGraph `StateGraph` 实现。管理任务分解、调度和状态流转。
3. **认知层 (Cognition)**：封装 DeepSeek API，实现快慢思考切换，系统提示词管理。
4. **记忆层 (Memory)**：提供 `BaseMemory` 抽象，实现短期上下文压缩和长期经验存储。
5. **技能与工具层 (Skills & Tools)**：内置工具 (文件操作、Bash、代码执行) 和 MCP 客户端网关。
6. **资源层 (Resources)**：外部数据源、专业模型、Docker 沙箱等。

此外，横跨多个层的横切关注点：
- **安全与权限系统**：操作分级、用户确认、审计日志。
- **元认知系统**：错误自修复、结果自评、Skill 固化。

## 编码约定
- **类型提示**：所有函数和方法的参数与返回值必须添加完整的类型提示 (Typing)。
- **文档字符串**：所有 public 函数/类必须有 Google 风格 docstring，清晰描述功能、Args、Returns、Raises。
- **异步优先**：涉及 I/O 操作 (API 调用、MCP 通信) 的方法使用 `async/await`。
- **错误处理**：不要广撒 `try-except`，应精准捕获可预期异常，并在关键路径使用断言确保数据完整性。
- **工具定义**：内置工具使用 `@tool` 装饰器，在装饰器中描述输入输出模式。
- **配置管理**：使用 `pydantic-settings` 管理所有配置，从环境变量或 `.env` 文件加载。
- **日志**：使用标准库 `logging` 模块，不同层级设置合适的日志级别。

## 开发工作流 (如何使用 Claude Code 高效开发)
### 1. 任务分解原则
将功能拆解为原子化任务，每个任务聚焦于**单个文件或单个明确功能**。例如：
- ✅ "在 `src/memory/loom_adapter.py` 中实现 `LoomMemoryAdapter` 类，继承 `BaseMemory`，实现 `store` 和 `search` 方法。"
- ❌ "帮我搭建整个记忆系统"

### 2. 利用子代理并行开发
对于独立的模块，使用 `/task` 指令启动子代理并行开发，避免上下文污染。

### 3. 代码审查与质量保证
每次提交前，对变更进行审查。

### 4. 测试驱动开发
- 为每个模块编写全面的单元测试和集成测试。
- 对于关键路径 (如 ReAct 循环、MCP 工具调用)，必须编写 E2E 测试。
- 提交代码前，确保 `pytest` 全部通过。

### 5. 渐进式重构
当需要修改已有模块时，优先创建新组件实现新逻辑，保留旧接口，通过测试后切换调用方，最后移除旧代码。避免直接修改稳定运行的代码。

## 关键文件与目录结构 (规划)

## Agent skills

### Issue tracker

Issues live in this repo's GitHub Issues, managed via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Chinese label vocabulary: 待评估, 等待反馈, AI可处理, 需人工处理, 不予修复. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout: one `CONTEXT.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
