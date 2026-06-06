# BFCL Agent Eval — Agent 上下文感知的 Tool Calling 评测框架

在 BFCL (Berkeley Function Calling Leaderboard) 标准评测之上，
注入 Agent 上下文（System Prompt + Memory + Toolset 约束），
实现**三层评测**，揭示 Agent 在真实环境中的工具调用质量。

## 核心区分：BFCL vs Agent Eval

| | BFCL 标准评测 | Agent 上下文评测 |
|---|---|---|
| **评测对象** | LLM 裸模型的 function calling | Agent 系统（prompt + memory + toolset）|
| **正确答案** | 唯一、确定 | 依赖于 Agent 上下文配置 |
| **判定逻辑** | 工具名 + 参数是否匹配 | 三层：工具名 → 参数 → 上下文合理性 |

## 三层评测

```
Layer 1 — Tool Name Match     语义: "调用的工具对不对？"
Layer 2 — Parameter Correctness  语义: "参数填得对不对？"
Layer 3 — Context-Aware Judgment 语义: "在 Agent 约束下，这个选择合理吗？"
```

**Layer 3 的核心价值**: 当 Agent 受其上下文约束而做出"看起来不对但实际合理"的选择时，不回错误地判负。

典型场景:
- 隐私规则要求先验证身份 → 合理拒绝调用用户数据工具
- 工具不在 Agent 的可用工具集中 → 合理降级到替代工具
- 记忆中已有数据 → 合理跳过重复查询

## 项目结构

```
bfcl_evals/
├── main.py                 # 主入口（标准 BFCL + Agent Eval 两种模式）
├── agent_context.py        # Agent 上下文配置系统
├── agent_eval.py           # 三层评测器
├── mock_runner.py          # Mock Agent（不依赖真实 API 验证框架）
├── agent_configs/          # Agent 配置示例
│   ├── default.yaml          基线：无任何约束
│   ├── strict_privacy.yaml   隐私优先的客服 Agent
│   ├── limited_toolset.yaml  只有 search + calculate 的受限 Agent
│   └── memory_aware.yaml     已有用户记忆的 Agent
├── .env                    # API 配置（OPENAI_API_KEY / OPENAI_BASE_URL / MOCK_MODE）
└── pyproject.toml          # 项目依赖
```

## 快速开始

### 1. 配置环境

```bash
# 编辑 .env，配置你的 API
OPENAI_API_KEY=sk-xxx                              # 必填
OPENAI_BASE_URL=https://api.openai.com/v1          # 支持任意 OpenAI 兼容服务
EVAL_MODEL=openai:gpt-4o-mini                      # 评测模型
MOCK_MODE=true                                     # 先开 mock 模式验证框架
```

### 2. Mock 模式运行（无需 API）

```bash
# 用 uv 运行
uv run python main.py --agent-eval --agent-config agent_configs/strict_privacy.yaml --limit 10

# 或直接 .venv
.venv/bin/python3 main.py --agent-eval --agent-config agent_configs/strict_privacy.yaml --limit 10
```

### 3. 真实 API 模式

```bash
# 1. 先在 .env 中设置 MOCK_MODE=false，或使用 --no-mock 覆盖
# 2. 确保 EVAL_MODEL 和 OPENAI_BASE_URL 已正确配置
uv run python main.py --agent-eval --agent-config agent_configs/strict_privacy.yaml --no-mock --limit 10
```

### 4. 标准 BFCL 评测

```bash
uv run python main.py --category simple_python --limit 10
```

## 自定义 Agent 配置

创建 YAML 文件定义你的 Agent:

```yaml
context_id: my_agent
description: "我的 Agent —— 带工具限制和隐私规则"
system_prompt: |
  You are a code review assistant...

toolset:
  allowed_tools: [search, calculate]     # 仅开放这两个工具
  blocked_tools: [delete_file]           # 禁止删除文件

memory:
  user_project:
    value: {name: "myapp", language: "python"}
    source: previous_turn

behavioral_rules:
  - rule_id: no_delete
    description: "永远不要删除文件"
    trigger_condition: "delete, remove, rm"
    effect_on_tools:
      delete_file: must_not_call
```

## API 兼容性

通过 `.env` 配置 `OPENAI_BASE_URL`，支持任意 OpenAI 兼容的 API 服务:
- OpenAI 官方
- Azure OpenAI
- 本地 vLLM / Ollama
- 其他兼容服务（DeepSeek, Qwen, etc.）
