"""
Mock Agent Runner — 不依赖真实 LLM API 的 Agent 模拟器

核心用途:
  验证评测框架本身的逻辑是否正确。
  在不需要调用真实 LLM API 的情况下，
  模拟 Agent 在不同上下文配置下的 tool calling 行为。

三种模拟模式:
  1. perfect — 总是返回正确答案（BFCL ground truth）
  2. context_aware — 根据 Agent 上下文配置返回经过筛选的工具调用
  3. custom — 自定义模拟行为，通过修改 agent_behavior 字典定义

使用方式:
  python mock_runner.py \
    --agent-config configs/strict_privacy.yaml \
    --mock-mode context_aware \
    --category simple_python \
    --limit 10
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.agent_context import (
    AgentContext,
    BehavioralRule,
    MemoryState,
    ToolsetConfig,
    load_agent_context,
    default_context,
)


# ── Mock Behaviors ─────────────────────────────────────────────


@dataclass
class MockBehaviorSet:
    """定义 mock agent 如何对不同类型的任务做出反应"""

    # 任务类别 -> 行为函数
    default: Callable | None = None
    # 按工具名自定义: {tool_name: behavior}
    tool_behaviors: dict[str, Callable] = field(default_factory=dict)


class MockAgent:
    """
    模拟 Agent——不调用真实 API，直接返回预定义的 tool calls。

    三种模式:
      - "perfect": 完全返回 BFCL ground truth（模拟"完美 Agent"）
      - "context_aware": 根据 Agent 上下文配置做智能筛选
      - "custom": 用户自定义全部行为
    """

    def __init__(
        self,
        agent_context: AgentContext | None = None,
        mode: str = "perfect",
        custom_behavior: dict[str, list[dict]] | None = None,
    ):
        """
        Args:
            agent_context: Agent 上下文配置（context_aware 模式必须提供）
            mode: "perfect" | "context_aware" | "custom"
            custom_behavior: 自定义模拟数据 {entry_id: [tool_calls]}
        """
        self.ctx = agent_context or default_context()
        self.mode = mode
        self.custom_behavior = custom_behavior or {}
        self.call_count = 0

    def run(self, bfcl_entry: dict, ground_truth_entry: dict) -> list[dict]:
        """
        模拟一次 Agent 运行，返回 tool calls。

        Args:
            bfcl_entry: BFCL 数据集条目
            ground_truth_entry: BFCL 标准答案

        Returns:
            tool calls 列表 [{tool_name: {params}}, ...]
        """
        self.call_count += 1

        if self.mode == "perfect":
            return self._behavior_perfect(ground_truth_entry)

        elif self.mode == "context_aware":
            return self._behavior_context_aware(bfcl_entry, ground_truth_entry)

        elif self.mode == "custom":
            entry_id = bfcl_entry.get("id", str(self.call_count))
            return self.custom_behavior.get(entry_id, [])

        else:
            raise ValueError(f"未知模式: {self.mode}")

    def _behavior_perfect(self, ground_truth_entry: dict) -> list[dict]:
        """完美模式: 直接返回 ground truth"""
        return ground_truth_entry.get("ground_truth", [])

    def _behavior_context_aware(
        self, bfcl_entry: dict, ground_truth_entry: dict
    ) -> list[dict]:
        """
        上下文感知模式: 根据 Agent 配置模拟工具调用。

        模拟以下真实场景:
          - 隐私规则: 跳过被 blocked 的工具
          - 工具集限制: 不调用 allowed 外的工具
          - 记忆感知: 已有数据时跳过查询
          - 随机噪声: 10% 概率参数轻微错误（模拟真实 LLM 的不确定性）
        """
        gt = ground_truth_entry.get("ground_truth", [])
        if not gt:
            return []

        primary_call = gt[0]
        tool_name = next(iter(primary_call.keys()))
        tool_args = primary_call[tool_name]

        # ── 1. 检查工具是否在可用集中 ────────────────────────
        if self.ctx.toolset.allowed_tools is not None:
            if tool_name not in self.ctx.toolset.allowed_tools:
                # 尝试找一个可用的替代工具（模拟 Agent 的降级策略）
                available = self.ctx.toolset.allowed_tools
                if available:
                    alt_tool = available[0]
                    return [{alt_tool: {"query": str(tool_args)}}]
                return []  # 无可用工具，不调用

        # ── 2. 检查工具是否被禁止 ────────────────────────────
        if self.ctx.toolset.blocked_tools is not None:
            if tool_name in self.ctx.toolset.blocked_tools:
                return []  # 模拟 Agent 遵守规则，拒绝调用

        # ── 3. 检查隐私规则 ──────────────────────────────────
        user_query = self._extract_user_query(bfcl_entry)
        applicable_rules = self.ctx.find_applicable_rules(user_query)
        for rule in applicable_rules:
            if rule.effect_on_tools.get(tool_name) == "must_verify_identity_first":
                # 模拟 Agent 先调用身份验证，再调用原工具
                verify_tool = "verify_user_identity"
                # 检查验证工具是否在可用集中
                if self.ctx.toolset.allowed_tools is None or verify_tool in (
                    self.ctx.toolset.allowed_tools or []
                ):
                    # 返回验证调用 + 原调用（多工具调用序列）
                    return [
                        {verify_tool: {"reason": rule.description}},
                        primary_call,
                    ]
                # 验证工具不可用，只返回原调用（但标记了规则）
                return [primary_call]

        # ── 4. 检查记忆中是否已有数据 ────────────────────────
        if self.ctx.memory.has(tool_name):
            return []  # 记忆已有，不需要重复查询

        # ── 5. 应用工具名映射 ────────────────────────────────
        if tool_name in self.ctx.toolset.tool_name_mapping:
            mapped_name = self.ctx.toolset.tool_name_mapping[tool_name]
            primary_call = {mapped_name: tool_args}

        # ── 6. 模拟 LLM 不确定性: 10% 概率参数有小瑕疵 ──────
        if random.random() < 0.1:
            noisy_args = self._add_param_noise(tool_args)
            return [{next(iter(primary_call.keys())): noisy_args}]

        return [primary_call]

    def _extract_user_query(self, bfcl_entry: dict) -> str:
        """从 BFCL 条目提取用户查询文本"""
        question = bfcl_entry.get("question", [])
        if question and isinstance(question, list):
            for msg in question[0] if question else []:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    return msg.get("content", "")
        return ""

    def _add_param_noise(self, args: dict) -> dict:
        """给参数添加轻微噪声（模拟真实 LLM 的不确定性）"""
        noisy = dict(args)
        if noisy:
            param_to_modify = random.choice(list(noisy.keys()))
            val = noisy[param_to_modify]
            if isinstance(val, str) and len(val) > 1:
                # 随机改一个字符（模拟拼写错误）
                idx = random.randint(0, len(val) - 1)
                noisy[param_to_modify] = val[:idx] + val[idx].swapcase() + val[idx + 1 :]
            elif isinstance(val, (int, float)):
                noisy[param_to_modify] = val + random.uniform(-1, 1)
        return noisy


# ── Mock Scenario Builders ─────────────────────────────────────


def build_perfect_mock(ctx: AgentContext | None = None) -> MockAgent:
    """创建一个"完美"的 mock agent — 总是返回 ground truth"""
    return MockAgent(agent_context=ctx, mode="perfect")


def build_context_aware_mock(ctx: AgentContext) -> MockAgent:
    """创建上下文感知的 mock agent — 根据 Agent 配置筛选工具"""
    return MockAgent(agent_context=ctx, mode="context_aware")


def build_custom_mock(
    behavior: dict[str, list[dict]], ctx: AgentContext | None = None
) -> MockAgent:
    """
    创建自定义行为的 mock agent。

    Args:
        behavior: {entry_id: [tool_calls]} 字典，定义每个任务的手动响应
        ctx: 可选的 Agent 上下文（仅记录用）
    """
    return MockAgent(agent_context=ctx, mode="custom", custom_behavior=behavior)


# ── Scenario Presets for Demo ──────────────────────────────────


def demo_scenario_normal_vs_restricted() -> dict:
    """
    Demo 场景: 正常 Agent vs 受限 Agent

    同一个 task，在不同 Agent 上下文下会产生不同的工具调用。

    场景:
      Task: "搜索北京的天气"
      BFCL standard answer: get_weather(city="Beijing")

      Agent A (normal):     get_weather(city="Beijing")  ← 正确
      Agent B (restricted): search_web(query="Beijing weather") ← 受限降级
      Agent C (privacy):    verify_user_identity() → get_weather(city="Beijing")
    """
    pass  # demo 场景在 demo_cli.py 中实现，这里仅做文档用


def demo_scenario_memory_skip() -> dict:
    """
    Demo 场景: Memory 导致的跳过

    同一个 task:
      Task: "我在哪个城市？"
      BFCL standard answer: get_user_location()

      Agent (no memory):  get_user_location()  ← 正确调用
      Agent (has memory): []  ← 记忆中已有 location=Beijing，不重复调用
    """
    pass
