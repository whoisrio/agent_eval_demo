"""
BFCL Tool Adapter — 将 BFCL 工具定义适配为 LangChain/DeepAgents 可用的工具格式。

生产场景: 你的 Agent 已经深度使用 deepagents，评测时需要把 BFCL 评测集的
工具定义注入到 deepagents 的 tool pipeline 中。直接传 dict 可能格式不兼容，
需要经过此适配器转换为 LangChain BaseTool 实例。

两种模式:
  1. langchain_tool — 转换为 langchain_core.tools.BaseTool 实例
     适用于: create_deep_agent(tools=adapted_tools, ...)
  2. openai_schema — 转换为 OpenAI API 标准嵌套格式
     适用于: 直接调用 openai SDK

使用方式:
  from bfcl_tool_adapter import adapt_bfcl_tools
  tools = adapt_bfcl_tools(bfcl_entry["function"], mode="langchain_tool")
  agent = create_deep_agent(model=..., tools=tools)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ── Pydantic Model 动态生成 ────────────────────────────────────


def _type_to_python(bfcl_type: str) -> type:
    """BFCL 类型名 → Python 类型"""
    mapping = {
        "integer": int,
        "int": int,
        "number": float,
        "float": float,
        "string": str,
        "str": str,
        "boolean": bool,
        "bool": bool,
        "array": list,
        "object": dict,
        "list": list,
        "dict": dict,
    }
    return mapping.get(bfcl_type, str)


def _build_args_schema(
    tool_name: str,
    parameters: dict,
) -> type:
    """
    根据 BFCL 工具的参数定义，动态生成 Pydantic BaseModel (args_schema)。

    Args:
        tool_name: 工具名称，用于生成唯一的 model 类名
        parameters: BFCL 的 parameters 块 (JSON Schema 格式)

    Returns:
        动态生成的 Pydantic BaseModel 子类
    """
    from pydantic import BaseModel, Field, create_model

    props = parameters.get("properties", {})
    required = set(parameters.get("required", []))

    fields_def: dict[str, Any] = {}
    for param_name, param_info in props.items():
        param_type = param_info.get("type", "string")
        description = param_info.get("description", "")

        python_type = _type_to_python(param_type)
        default = ... if param_name in required else None

        fields_def[param_name] = (python_type, Field(default=default, description=description))

    if not fields_def:
        fields_def["query"] = (str, Field(default="", description="Query string"))

    model_name = f"{tool_name}_Args"
    # 清理类名，确保是合法 Python 标识符
    model_name = "".join(c if c.isalnum() else "_" for c in model_name)

    return create_model(model_name, **fields_def)  # type: ignore[call-overload]


# ── Core Adapter ───────────────────────────────────────────────


def _dummy_executor(tool_name: str):
    """生成占位执行函数——评测时不需要真正执行工具"""

    def dummy(**kwargs) -> str:
        return json.dumps({"tool": tool_name, "args": kwargs, "status": "not_executed_in_eval"})

    dummy.__name__ = tool_name
    return dummy


def adapt_bfcl_tools(
    bfcl_functions: list[dict],
    mode: str = "langchain_tool",
) -> list[Any]:
    """
    将 BFCL 函数定义适配为目标格式。

    Args:
        bfcl_functions: BFCL 评测条目中的 function 列表
            [{name, description, parameters: {type, properties, required}}, ...]
        mode: 目标格式
            - "langchain_tool": langchain_core.tools.StructuredTool 实例
            - "openai_dict": OpenAI API 兼容的 tool dict 列表 (嵌套格式)
            - "langgraph_dict": deepagents create_deep_agent 接受的 dict 格式

    Returns:
        适配后的工具列表

    Raises:
        ValueError: mode 或参数格式不合法
    """
    if mode == "langchain_tool":
        return _adapt_to_langchain_tools(bfcl_functions)
    elif mode == "openai_dict":
        return _adapt_to_openai_dicts(bfcl_functions)
    elif mode == "langgraph_dict":
        return _adapt_to_langgraph_dicts(bfcl_functions)
    else:
        raise ValueError(f"未知适配模式: {mode}。支持: langchain_tool, openai_dict, langgraph_dict")


def _adapt_to_langchain_tools(bfcl_functions: list[dict]) -> list[Any]:
    """适配为 LangChain StructuredTool 实例"""
    from langchain_core.tools import StructuredTool

    tools = []
    for func in bfcl_functions:
        name = func.get("name", "")
        description = func.get("description", "")
        parameters = func.get("parameters", {})

        if not name:
            logger.warning("跳过无名函数: %s", func)
            continue

        args_schema = _build_args_schema(name, parameters)

        tool = StructuredTool(
            name=name,
            description=description,
            args_schema=args_schema,
            func=_dummy_executor(name),
        )
        tools.append(tool)

    return tools


def _adapt_to_openai_dicts(bfcl_functions: list[dict]) -> list[dict]:
    """适配为 OpenAI API 标准嵌套格式"""
    tools = []
    for func in bfcl_functions:
        name = func.get("name", "")
        description = func.get("description", "")
        parameters = func.get("parameters", {})

        # 确保 parameters.type 是 "object"（OpenAI API 要求）
        if "type" not in parameters:
            parameters = {"type": "object", **parameters}
        elif parameters.get("type") == "dict":
            parameters = {**parameters, "type": "object"}

        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })

    return tools


def _adapt_to_langgraph_dicts(bfcl_functions: list[dict]) -> list[dict]:
    """
    适配为 deepagents create_deep_agent 可接受的 dict 格式。

    deepagents 在内部会调用 langchain 的 tool 解析器，
    需要提供足够的信息让它生成有效的工具定义。
    """
    tools = []
    for func in bfcl_functions:
        name = func.get("name", "")
        description = func.get("description", "")
        parameters = func.get("parameters", {})

        tools.append({
            "name": name,
            "description": description,
            "parameters": parameters,
            # 标记为 BFCL 评测工具，避免与 deepagents 内置工具混淆
            "metadata": {"source": "bfcl_eval"},
        })

    return tools


# ── Filter: 排除 deepagents 内置工具 ───────────────────────────


DEEPAGENTS_BUILTIN_TOOLS = {
    "write_todos", "ls", "read_file", "write_file",
    "edit_file", "glob", "grep", "execute", "task",
}


def filter_bfcl_only_tools(tools: list[Any], mode: str = "openai_dict") -> list[Any]:
    """
    从工具列表中过滤掉 deepagents 的内置工具，只保留 BFCL 评测工具。

    用于直接调用 OpenAI API 时，排除内置工具避免格式兼容问题。

    Args:
        tools: 工具列表
        mode: 工具格式 ("openai_dict" 或 "langchain_tool")

    Returns:
        仅包含 BFCL 工具的子集
    """
    if mode == "openai_dict":
        return [
            t for t in tools
            if t.get("function", {}).get("name", "") not in DEEPAGENTS_BUILTIN_TOOLS
        ]
    elif mode == "langchain_tool":
        return [
            t for t in tools
            if getattr(t, "name", "") not in DEEPAGENTS_BUILTIN_TOOLS
        ]
    return tools


# ── Test Helper ─────────────────────────────────────────────────


def validate_adapted_tools(
    tools: list[Any],
    mode: str,
) -> dict:
    """
    验证适配后的工具列表是否符合预期格式。

    Returns:
        {
            "valid": bool,
            "total": int,
            "errors": list[str],
            "tool_names": list[str],
        }
    """
    errors = []
    tool_names = []

    for i, tool in enumerate(tools):
        if mode == "langchain_tool":
            name = getattr(tool, "name", None)
            if not name:
                errors.append(f"工具 {i}: 缺少 name")
            elif not getattr(tool, "args_schema", None):
                errors.append(f"工具 {i} ({name}): 缺少 args_schema")
            if name:
                tool_names.append(name)

        elif mode == "openai_dict":
            func_block = tool.get("function", {})
            name = func_block.get("name", "")
            if not name:
                errors.append(f"工具 {i}: 缺少 function.name")
            tool_names.append(name or "<unnamed>")

    return {
        "valid": len(errors) == 0,
        "total": len(tools),
        "errors": errors,
        "tool_names": tool_names,
    }
