"""
General ReAct Agent — 通用思考-行动-观察循环 Agent

基于 deepagents + langchain-openai，ReAct 模式处理用户问题。

ReAct 循环:
  Thought → Action (tool call) → Observation → Thought → ... → Final Answer

内置工具:
  - tavily_search: 联网搜索
  - calculator: 数学计算
  - shell: 命令执行 (deepagents 内置)
  - file: 文件读写 (deepagents 内置)

使用方式:
  from app.agent.general_agent import create_react_agent
  agent = create_react_agent()
  result = agent.invoke({"messages": [{"role": "user", "content": "..."}]})
"""

from __future__ import annotations

import math
import os
from typing import Any

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_core.tools import tool

from app.agent.tools import web_search, web_fetch

load_dotenv()

# 兼容 langchain-openai: 读取 OPENAI_BASE_URL → OPENAI_API_BASE
if os.getenv("OPENAI_BASE_URL") and not os.getenv("OPENAI_API_BASE"):
    os.environ["OPENAI_API_BASE"] = os.getenv("OPENAI_BASE_URL")

# ── Agent System Prompt ────────────────────────────────────────

SYSTEM_PROMPT = """你是一个专业的智能助手，使用 ReAct (Reasoning + Acting) 模式来解决问题。

## 工作流程

对于每个问题，你必须遵循以下步骤：

1. **Thought (思考)**: 分析用户问题，确定需要什么信息、用什么工具
2. **Action (行动)**: 调用合适的工具获取信息或执行操作
3. **Observation (观察)**: 查看工具返回的结果
4. **重复 1-3** 直到有足够信息回答
5. **Final Answer (最终答案)**: 给出简洁、准确的最终答案

## 可用工具

- `web_search`: 联网搜索最新信息。返回标题+摘要+URL
- `web_fetch`: 抓取网页正文。拿到 URL 后用它读详细内容
- `calculator`: 执行数学计算，支持四则运算、幂运算、三角函数等
- `shell`: 执行命令行操作（文件浏览、数据处理、代码运行等）
- 文件工具: 读写文件（read_file / write_file / edit_file / glob / grep）

## 规则

- 先用 web_search 搜索，拿到 URL 后用 web_fetch 读全文
- 不要调用 read_file 读 URL——它不是本地文件，用 web_fetch
- 涉及计算时，使用 calculator 工具
- **最终答案必须简洁**：直接给出答案本身，不要带长篇解释
- 如果工具调用失败，尝试替代方案而不是放弃"""


# ── Custom Tools ───────────────────────────────────────────────


@tool
def calculator(expression: str) -> str:
    """执行数学计算。支持 + - * / ** sqrt sin cos tan log 等运算。

    Args:
        expression: 数学表达式，如 "2 + 3 * 4" 或 "sqrt(16)"
    """
    allowed_names = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "abs": abs,
        "pi": math.pi,
        "e": math.e,
        "pow": pow,
        "round": round,
        "ceil": math.ceil,
        "floor": math.floor,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"计算结果: {expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"


# ── Agent Factory ──────────────────────────────────────────────


def create_react_agent(
    model: str | None = None,
    tools: list[Any] | None = None,
    system_prompt: str | None = None,
) -> Any:
    """创建 ReAct Agent 实例。

    Args:
        model: 模型标识符，如 'openai:gpt-4o-mini'，默认从 EVAL_MODEL 环境变量读取
        tools: 额外工具列表，会追加到默认工具后面
        system_prompt: 自定义系统提示词，默认使用内置 ReAct prompt

    Returns:
        deepagents CompiledStateGraph，可直接 invoke
    """
    import os as _os

    # 初始化 LangFuse tracing（幂等）
    from app.agent.tracing import init_tracing
    init_tracing()

    resolved_model = model or _os.getenv("EVAL_MODEL", "openai:gpt-4o-mini")
    # 自动补全 provider 前缀
    if ":" not in resolved_model and _os.getenv("OPENAI_BASE_URL"):
        resolved_model = f"openai:{resolved_model}"

    default_tools = [web_search, web_fetch, calculator]
    if tools:
        default_tools.extend(tools)

    # deepagents 的 openai: 前缀默认使用 Responses API
    # 而 OpenAI 兼容服务通常只支持 Chat Completions API
    # 当配置了自定义 base_url 时，直接构造 ChatOpenAI 实例绕过此问题
    if resolved_model.startswith("openai:") and _os.getenv("OPENAI_BASE_URL"):
        from langchain_openai import ChatOpenAI

        model_instance = ChatOpenAI(
            model=resolved_model.partition(":")[2],
            openai_api_key=_os.getenv("OPENAI_API_KEY"),
            openai_api_base=_os.getenv("OPENAI_API_BASE") or _os.getenv("OPENAI_BASE_URL"),
            temperature=0,
        )
        model_arg: str | Any = model_instance
    else:
        model_arg = resolved_model

    agent = create_deep_agent(
        model=model_arg,
        tools=default_tools,
        system_prompt=system_prompt or SYSTEM_PROMPT,
    )

    from app.agent.tracing import get_callback

    handler = get_callback()
    if handler:
        agent = agent.with_config({"callbacks": [handler]})

    return agent


# ── Quick Test ─────────────────────────────────────────────────

if __name__ == "__main__":
    agent = create_react_agent()
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "计算 (3.14 * 2) 的平方，然后告诉我 π 的前 5 位小数"}]}
    )
    # 提取最终回答
    for msg in result.get("messages", []):
        if hasattr(msg, "content") and msg.content and not hasattr(msg, "tool_calls"):
            print(msg.content)
