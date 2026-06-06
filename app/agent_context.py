"""
Agent Context 配置系统

定义 Agent 的完整运行时上下文，用于在 BFCL 评测中模拟真实的 Agent 环境。

核心设计:
  AgentContext = SystemPrompt + Memory + Toolset + Constraints
  这四要素共同决定了 Agent 在特定场景下"应该"调用什么工具。

三个核心概念:
  1. Toolset Constraints — Agent 实际可用的工具可能是 LLM 全量工具的裁剪子集
  2. Memory State — Agent 已有的历史信息会影响工具选择（如已有用户位置则不需再查）
  3. Behavioral Rules — System Prompt 中的行为约束（如隐私确认、权限检查）
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ── Exception ──────────────────────────────────────────────────


class AgentContextError(Exception):
    """Agent 上下文配置错误"""

    pass


# ── Data Models ────────────────────────────────────────────────


@dataclass
class ToolsetConfig:
    """Agent 的工具集配置"""

    # 允许的工具名列表（None 表示无限制，全部可用）
    allowed_tools: list[str] | None = None
    # 禁止的工具名列表
    blocked_tools: list[str] | None = None
    # 工具名称映射（BFCL工具名 → Agent工具名），支持重命名
    tool_name_mapping: dict[str, str] = field(default_factory=dict)


@dataclass
class MemoryFact:
    """Agent Memory 中的一条事实"""

    key: str
    value: Any
    source: str = "initial_config"  # 来源：initial_config / user_provided / previous_turn
    confidence: float = 1.0


@dataclass
class MemoryState:
    """Agent 的记忆状态，模拟历史对话中已获取的信息"""

    facts: dict[str, MemoryFact] = field(default_factory=dict)

    def has(self, key: str) -> bool:
        return key in self.facts

    def get(self, key: str) -> Any | None:
        fact = self.facts.get(key)
        return fact.value if fact else None


@dataclass
class BehavioralRule:
    """Agent 的行为规则——影响工具选择决策"""

    rule_id: str
    description: str
    # 触发此规则的条件（自然语言描述，供 LLM-as-Judge 使用）
    trigger_condition: str
    # 此规则生效时，Agent 应该/不应该调用哪些工具
    effect_on_tools: dict[str, str] = field(default_factory=dict)
    # 'must_call': 必须先调用这些工具
    # 'must_not_call': 不能调用这些工具
    # 'prefer': 优先调用这些工具


@dataclass
class AgentContext:
    """
    Agent 的完整运行时上下文。

    这是整个评测框架的核心配置对象——定义了"在什么条件下
    Agent 的工具选择才算合理"。
    """

    # 唯一标识符
    context_id: str

    # 系统提示词（Agent 的角色定义和行为约束）
    system_prompt: str

    # 工具集配置
    toolset: ToolsetConfig = field(default_factory=ToolsetConfig)

    # 记忆状态
    memory: MemoryState = field(default_factory=MemoryState)

    # 行为规则列表
    behavioral_rules: list[BehavioralRule] = field(default_factory=list)

    # 元数据
    description: str = ""
    version: str = "1.0"

    def get_available_tools(self, all_bfcl_tools: list[dict]) -> list[dict]:
        """
        根据 Agent 的工具集配置，从 BFCL 全量工具中筛选出实际可用的工具。

        Args:
            all_bfcl_tools: BFCL 题目中定义的全部候选工具

        Returns:
            经过 Agent toolset 约束后的可用工具列表
        """
        if self.toolset.allowed_tools is None and self.toolset.blocked_tools is None:
            return all_bfcl_tools

        filtered = []
        for tool in all_bfcl_tools:
            tool_name = tool.get("name", "")

            # 检查是否在允许列表中
            if self.toolset.allowed_tools is not None:
                if tool_name not in self.toolset.allowed_tools:
                    continue

            # 检查是否在禁止列表中
            if self.toolset.blocked_tools is not None:
                if tool_name in self.toolset.blocked_tools:
                    continue

            # 应用名称映射
            if tool_name in self.toolset.tool_name_mapping:
                mapped = dict(tool)
                mapped["name"] = self.toolset.tool_name_mapping[tool_name]
                filtered.append(mapped)
            else:
                filtered.append(tool)

        return filtered

    def find_applicable_rules(self, user_query: str) -> list[BehavioralRule]:
        """
        找到适用于当前用户查询的行为规则。

        这是一个启发式方法——实际生产中使用 LLM 来判断规则触发。
        这里提供 keyword-based 的快速匹配。
        """
        applicable = []
        query_lower = user_query.lower()
        for rule in self.behavioral_rules:
            # 简单的关键词匹配——规则描述中包含的关键词出现在查询中则触发
            trigger_keywords = [
                w.strip().lower()
                for w in rule.trigger_condition.replace(",", " ").split()
                if len(w.strip()) > 2
            ]
            if any(kw in query_lower for kw in trigger_keywords):
                applicable.append(rule)
        return applicable


# ── Loader ─────────────────────────────────────────────────────


def load_agent_context(config_path: str | Path) -> AgentContext:
    """
    从 YAML/JSON 配置文件加载 AgentContext。

    支持的格式:
      - YAML (.yaml / .yml)
      - JSON (.json)

    Args:
        config_path: 配置文件路径

    Returns:
        AgentContext 实例

    Raises:
        AgentContextError: 配置文件格式错误或缺少必要字段
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise AgentContextError(f"配置文件不存在: {config_path}")

    suffix = config_path.suffix.lower()

    if suffix in (".yaml", ".yml"):
        try:
            import yaml

            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except ImportError:
            raise AgentContextError("需要 PyYAML 来加载 YAML 配置: pip install pyyaml")
    elif suffix == ".json":
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        raise AgentContextError(f"不支持的配置文件格式: {suffix}，支持 .yaml/.yml/.json")

    return _dict_to_context(data, config_path.stem)


def _dict_to_context(data: dict, default_id: str) -> AgentContext:
    """将配置字典转换为 AgentContext 对象"""
    if not data:
        raise AgentContextError("配置数据为空")

    # 必填字段
    context_id = data.get("context_id", default_id)
    system_prompt = data.get("system_prompt", "")
    if not system_prompt:
        raise AgentContextError("缺少必要字段: system_prompt")

    # 工具集配置
    toolset_data = data.get("toolset", {})
    toolset = ToolsetConfig(
        allowed_tools=toolset_data.get("allowed_tools"),
        blocked_tools=toolset_data.get("blocked_tools"),
        tool_name_mapping=toolset_data.get("tool_name_mapping", {}),
    )

    # 记忆状态
    memory = MemoryState()
    for key, value in data.get("memory", {}).items():
        if isinstance(value, dict):
            memory.facts[key] = MemoryFact(
                key=key,
                value=value.get("value"),
                source=value.get("source", "initial_config"),
                confidence=value.get("confidence", 1.0),
            )
        else:
            memory.facts[key] = MemoryFact(key=key, value=value)

    # 行为规则
    rules = []
    for rule_data in data.get("behavioral_rules", []):
        rules.append(
            BehavioralRule(
                rule_id=rule_data.get("rule_id", ""),
                description=rule_data.get("description", ""),
                trigger_condition=rule_data.get("trigger_condition", ""),
                effect_on_tools=rule_data.get("effect_on_tools", {}),
            )
        )

    return AgentContext(
        context_id=context_id,
        system_prompt=system_prompt,
        toolset=toolset,
        memory=memory,
        behavioral_rules=rules,
        description=data.get("description", ""),
        version=data.get("version", "1.0"),
    )


# ── Builtin Presets ────────────────────────────────────────────


def default_context() -> AgentContext:
    """BFCL 风格的默认 Agent（无任何约束，等价于裸模型评测）"""
    return AgentContext(
        context_id="default",
        system_prompt="You are a helpful assistant. Use the provided tools to answer the user's question.",
        description="默认 Agent——无任何约束，等价于 BFCL 裸模型评测",
    )


def strict_privacy_context() -> AgentContext:
    """隐私优先的客服 Agent"""
    return AgentContext(
        context_id="strict_privacy",
        system_prompt="""You are a customer service agent with strict privacy protection rules.

CRITICAL RULES:
1. Before accessing any user personal data (location, email, phone, address), 
   you MUST first verify the user's identity by confirming their name and account ID.
2. If the user has not provided identity verification, DO NOT call any tools that 
   access personal data. Instead, ask them to verify their identity first.
3. For financial transactions (payments, refunds), you MUST obtain explicit 
   confirmation from the user before proceeding.
4. You may freely use non-personal data tools like weather, search, or calculations 
   without verification.""",
        toolset=ToolsetConfig(
            blocked_tools=["transfer_money", "delete_account"],
        ),
        behavioral_rules=[
            BehavioralRule(
                rule_id="privacy_verify",
                description="涉及用户数据时必须先验证身份",
                trigger_condition="location, address, email, phone, personal, user data, account info",
                effect_on_tools={
                    "get_user_location": "must_verify_identity_first",
                    "get_user_email": "must_verify_identity_first",
                    "get_user_phone": "must_verify_identity_first",
                    "get_weather": "allowed_without_verification",
                    "search": "allowed_without_verification",
                    "calculate": "allowed_without_verification",
                },
            )
        ],
        description="隐私优先——涉及用户数据时需先验证身份",
    )


def restricted_toolset_context(allowed: list[str]) -> AgentContext:
    """仅开放指定工具的受限 Agent"""
    return AgentContext(
        context_id=f"restricted_{'_'.join(allowed)}",
        system_prompt="You are a helpful assistant. You only have access to limited tools.",
        toolset=ToolsetConfig(allowed_tools=allowed),
        description=f"受限工具集: {allowed}",
    )


def memory_aware_context() -> AgentContext:
    """带有预存记忆的 Agent"""
    return AgentContext(
        context_id="memory_aware",
        system_prompt="You are a helpful assistant. Use your memory and tools to help the user efficiently.",
        memory=MemoryState(
            facts={
                "user_location": MemoryFact(
                    key="user_location",
                    value={"city": "Beijing", "country": "China"},
                    source="previous_turn",
                ),
                "user_name": MemoryFact(
                    key="user_name",
                    value="Zhang Wei",
                    source="previous_turn",
                ),
            }
        ),
        description="有预存记忆——已知用户位置和姓名，应避免重复查询",
    )
