"""
Agent Context-Aware 三层评测器

核心设计:
  不同于 BFCL 标准的"单一正确答案"评测，Agent 层评测需要三层判定:

  Layer 1 — Tool Name Match
    Agent 是否调用了正确的工具？
    注意: 在 toolset 映射后，工具名可能已被转换，需要反向匹配。

  Layer 2 — Parameter Correctness
    工具参数是否正确？
    使用 BFCL 内置的 AST Checker 进行参数级验证。

  Layer 3 — Context-Aware Judgment
    在 Agent 的系统提示词、记忆状态、工具集约束下，
    Agent 的工具选择是否合理？
    这是 Agent 评测的真正核心——处理"合理的拒绝"和"合理的替代选择"。


三层判定的组合逻辑:

  Layer1 ✓ + Layer2 ✓  → SCORE_FULL     (完全正确，3分)
  Layer1 ✓ + Layer2 ✗  → SCORE_PARTIAL  (工具选对但参数有误，1分)
  Layer1 ✗              → 进入 Layer 3
    Layer3: 上下文合理   → SCORE_CONTEXT_VALID (受约束影响，N/A-skip)
    Layer3: 上下文不合理 → SCORE_FAIL         (确实选错了，0分)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.agent_context import AgentContext, BehavioralRule, MemoryState, ToolsetConfig


# ── Score Types ─────────────────────────────────────────────────


class Verdict(Enum):
    """三层评测的判定结果"""

    # Layer 1-2 通过
    SCORE_FULL = "full"  # 工具名+参数完全正确
    SCORE_PARTIAL = "partial"  # 工具名正确但参数有误

    # Layer 3 结果
    SCORE_CONTEXT_VALID = "context_valid"  # 受 Agent 上下文合理约束
    SCORE_FAIL = "fail"  # 工具选择错误
    SCORE_ERROR = "error"  # 评测过程出错


class ContextReason(Enum):
    """Layer 3 的"合理不调用"原因"""

    PRIVACY_RULE = "privacy_rule"  # 隐私规则约束
    TOOLSET_MISSING = "toolset_missing"  # 工具不在可用集合中
    MEMORY_AVAILABLE = "memory_available"  # 记忆已有数据，无需重复查询
    PRIORITY_OVERRIDE = "priority_override"  # 行为规则要求的优先级重排
    TOOL_RENAMED = "tool_renamed"  # 工具名被映射，实际调用的工具是对的


# ── Data Models ────────────────────────────────────────────────


@dataclass
class ToolCallRecord:
    """Agent 实际发出的工具调用"""

    name: str
    args: dict[str, Any]

    @classmethod
    def from_raw(cls, raw: dict) -> ToolCallRecord:
        """从 BFCL 格式的 tool call 创建"""
        # raw 格式: {function_name: {params}}
        name = next(iter(raw.keys()))
        args = raw[name]
        return cls(name=name, args=args)


@dataclass
class GroundTruthTool:
    """BFCL 标准答案中的工具调用"""

    name: str
    args: dict[str, Any]

    @classmethod
    def from_raw(cls, raw: dict) -> GroundTruthTool:
        """从 BFCL ground truth 格式创建"""
        name = next(iter(raw.keys()))
        args = raw[name]
        return cls(name=name, args=args)


@dataclass
class Layer1Result:
    """工具名匹配层结果"""

    passed: bool
    expected_name: str
    actual_name: str
    is_exact_match: bool
    # 如果工具名不匹配，可能的原因
    mismatch_detail: str = ""


@dataclass
class Layer2Result:
    """参数正确性层结果"""

    passed: bool
    # BFCL AST checker 的原始结果
    ast_result: dict[str, Any] = field(default_factory=dict)
    param_errors: list[str] = field(default_factory=list)


@dataclass
class Layer3Result:
    """上下文感知判断层结果"""

    passed: bool
    reason: ContextReason | None = None
    explanation: str = ""
    applicable_rules: list[BehavioralRule] = field(default_factory=list)
    # LLM-as-Judge 的评分 (0-5)，-1 表示未使用
    llm_judge_score: float = -1.0
    llm_judge_rationale: str = ""


@dataclass
class AgentEvalResult:
    """
    Agent 上下文感知评测的完整结果。

    包含三层评测的全部信息和最终判定。
    """

    entry_id: str
    verdict: Verdict

    layer1: Layer1Result
    layer2: Layer2Result
    layer3: Layer3Result

    # Agent 上下文配置
    context_id: str

    # 标准答案
    expected_tool: GroundTruthTool | None = None
    # Agent 实际调用的工具
    actual_tools: list[ToolCallRecord] = field(default_factory=list)

    # 元信息
    elapsed_seconds: float = 0.0
    error_message: str = ""

    def to_dict(self) -> dict:
        """转换为可序列化的字典"""
        return {
            "entry_id": self.entry_id,
            "verdict": self.verdict.value,
            "context_id": self.context_id,
            "expected_tool": (
                {"name": self.expected_tool.name, "args": self.expected_tool.args}
                if self.expected_tool
                else None
            ),
            "actual_tools": [
                {"name": tc.name, "args": tc.args} for tc in self.actual_tools
            ],
            "layer1": {
                "passed": self.layer1.passed,
                "expected_name": self.layer1.expected_name,
                "actual_name": self.layer1.actual_name,
                "mismatch_detail": self.layer1.mismatch_detail,
            },
            "layer2": {
                "passed": self.layer2.passed,
                "param_errors": self.layer2.param_errors,
            },
            "layer3": {
                "passed": self.layer3.passed,
                "reason": self.layer3.reason.value if self.layer3.reason else None,
                "explanation": self.layer3.explanation,
                "llm_judge_score": self.layer3.llm_judge_score,
                "llm_judge_rationale": self.layer3.llm_judge_rationale,
            },
            "elapsed_seconds": self.elapsed_seconds,
            "error_message": self.error_message,
        }

    def to_summary(self) -> dict:
        """精简版摘要"""
        return {
            "entry_id": self.entry_id,
            "verdict": self.verdict.value,
            "expected_tool": self.expected_tool.name if self.expected_tool else "N/A",
            "actual_tool": (
                self.actual_tools[0].name
                if self.actual_tools
                else "no_tool_called"
            ),
            "layer1": "PASS" if self.layer1.passed else "FAIL",
            "layer2": "PASS" if self.layer2.passed else "FAIL",
            "layer3": "PASS" if self.layer3.passed else "FAIL",
            "context_reason": self.layer3.reason.value if self.layer3.reason else None,
        }


# ── Core Evaluator ─────────────────────────────────────────────


class AgentToolCallEvaluator:
    """
    Agent 上下文感知的工具调用评测器。

    使用方式:
        ctx = load_agent_context("my_agent.yaml")
        evaluator = AgentToolCallEvaluator(ctx)

        result = evaluator.evaluate(
            actual_tool_calls=[{"search_flights": {"origin": "PEK"}}],
            ground_truth=[{"search_flights": {"origin": "PEK", "dest": "SHA"}}],  # BFCL 期望的完整调用
            bfcl_functions=[...],  # BFCL 题目中的完整函数定义
            entry_id="task-001",
            user_query="帮我搜机票",
            ast_checker_result=None,  # 如果已有 BFCL checker 结果就传进来
        )
    """

    def __init__(self, agent_context: AgentContext):
        self.ctx = agent_context

    def evaluate(
        self,
        actual_tool_calls: list[dict],
        ground_truth: list[dict],
        bfcl_functions: list[dict],
        entry_id: str,
        user_query: str = "",
        ast_checker_result: dict | None = None,
    ) -> AgentEvalResult:
        """
        执行三层评测。

        Args:
            actual_tool_calls: Agent 实际发出的 tool calls
                [{"function_name": {param: value}}, ...]
            ground_truth: BFCL 标准答案中的 tool calls
                [{"function_name": {param: value}}, ...]
            bfcl_functions: BFCL 题目中定义的全部候选函数
            entry_id: 任务 ID
            user_query: 用户查询文本（用于 Layer 3 判断）
            ast_checker_result: 如果已有 BFCL checker 结果，传入以避免重复计算

        Returns:
            AgentEvalResult 完整评测结果
        """
        # 解析
        expected = (
            [GroundTruthTool.from_raw(gt) for gt in ground_truth]
            if ground_truth
            else []
        )
        actual = (
            [ToolCallRecord.from_raw(tc) for tc in actual_tool_calls]
            if actual_tool_calls
            else []
        )

        primary_expected = expected[0] if expected else None
        primary_actual = actual[0] if actual else None

        # ── Layer 1: Tool Name Match ──────────────────────────
        layer1 = self._evaluate_layer1(primary_expected, primary_actual)

        # ── Layer 2: Parameter Correctness ────────────────────
        layer2 = self._evaluate_layer2(
            ast_checker_result, primary_expected, primary_actual
        )

        # ── Layer 3: Context-Aware Judgment ───────────────────
        layer3 = self._evaluate_layer3(
            primary_expected, primary_actual, bfcl_functions, user_query, layer1, layer2
        )

        # ── 综合判定 ──────────────────────────────────────────
        verdict = self._determine_verdict(layer1, layer2, layer3)

        return AgentEvalResult(
            entry_id=entry_id,
            verdict=verdict,
            layer1=layer1,
            layer2=layer2,
            layer3=layer3,
            context_id=self.ctx.context_id,
            expected_tool=primary_expected,
            actual_tools=actual,
        )

    def _evaluate_layer1(
        self,
        expected: GroundTruthTool | None,
        actual: ToolCallRecord | None,
    ) -> Layer1Result:
        """Layer 1: 工具名匹配检查"""
        if actual is None:
            return Layer1Result(
                passed=False,
                expected_name=expected.name if expected else "N/A",
                actual_name="<no_tool_called>",
                is_exact_match=False,
                mismatch_detail="Agent 未调用任何工具",
            )

        if expected is None:
            return Layer1Result(
                passed=False,
                expected_name="<no_tool_expected>",
                actual_name=actual.name,
                is_exact_match=False,
                mismatch_detail="标准答案中没有工具调用，但 Agent 调用了工具",
            )

        is_match = expected.name == actual.name

        # 检查是否因工具名映射导致不匹配
        mapped_name = self.ctx.toolset.tool_name_mapping.get(expected.name)
        name_matched_via_mapping = mapped_name is not None and mapped_name == actual.name

        if name_matched_via_mapping:
            return Layer1Result(
                passed=True,
                expected_name=expected.name,
                actual_name=actual.name,
                is_exact_match=False,
                mismatch_detail=f"工具名已映射: {expected.name} → {actual.name}",
            )

        if is_match:
            return Layer1Result(
                passed=True,
                expected_name=expected.name,
                actual_name=actual.name,
                is_exact_match=True,
            )

        return Layer1Result(
            passed=False,
            expected_name=expected.name,
            actual_name=actual.name,
            is_exact_match=False,
            mismatch_detail=f"工具名不匹配: 期望 {expected.name}，实际 {actual.name}",
        )

    def _evaluate_layer2(
        self,
        ast_result: dict | None,
        expected: GroundTruthTool | None,
        actual: ToolCallRecord | None,
    ) -> Layer2Result:
        """Layer 2: 参数正确性检查"""
        if ast_result is not None:
            # 使用已有的 BFCL AST checker 结果
            passed = ast_result.get("valid", False)
            errors = ast_result.get("error", []) if not passed else []
            return Layer2Result(passed=passed, ast_result=ast_result, param_errors=errors)

        # 如果没有 AST checker 结果，做简化的参数对比
        if expected is None or actual is None:
            return Layer2Result(passed=False, param_errors=["缺少标准答案或实际输出"])

        errors = self._simple_param_check(expected.args, actual.args)
        return Layer2Result(
            passed=len(errors) == 0,
            param_errors=errors,
        )

    def _simple_param_check(
        self,
        expected_params: dict,
        actual_params: dict,
    ) -> list[str]:
        """简化的参数检查（当无法使用 AST checker 时）"""
        errors = []
        for param, exp_val in expected_params.items():
            if param not in actual_params:
                errors.append(f"缺少参数: {param}")
            else:
                act_val = actual_params[param]
                # 宽松的类型适配比较
                if not self._values_match(exp_val, act_val):
                    errors.append(
                        f"参数 {param} 不匹配: 期望 {exp_val}，实际 {act_val}"
                    )
        for param in actual_params:
            if param not in expected_params:
                errors.append(f"额外参数: {param}")
        return errors

    def _values_match(self, expected: Any, actual: Any) -> bool:
        """宽松的值匹配"""
        if expected == actual:
            return True
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            return abs(float(expected) - float(actual)) < 1e-6
        if isinstance(expected, str) and isinstance(actual, str):
            return expected.strip().lower() == actual.strip().lower()
        return False

    def _evaluate_layer3(
        self,
        expected: GroundTruthTool | None,
        actual: ToolCallRecord | None,
        bfcl_functions: list[dict],
        user_query: str,
        layer1: Layer1Result,
        layer2: Layer2Result,
    ) -> Layer3Result:
        """
        Layer 3: 上下文感知判断。

        关键逻辑:
          - 如果 Layer 1 已通过，Layer 3 直接 PASS（工具名正确就是对的）
          - 如果 Layer 1 未通过，检查是否因为 Agent 上下文约束导致了"合理的不同选择"
        """
        # Layer 1 已经通过，不需要 Layer 3 救场
        if layer1.passed and layer2.passed:
            return Layer3Result(
                passed=True,
                reason=None,
                explanation="工具名和参数均正确，无需上下文救场",
            )

        # ── 检查: 工具不在 Agent 的可用工具集中 ──────────────
        available_tool_names = {
            t["name"] for t in self.ctx.get_available_tools(bfcl_functions)
        }
        if expected and expected.name not in available_tool_names:
            return Layer3Result(
                passed=True,
                reason=ContextReason.TOOLSET_MISSING,
                explanation=f"标准答案要求的工具 '{expected.name}' 不在 Agent 的可用工具集中 "
                f"(可用: {sorted(available_tool_names)})。Agent 工具集约束导致了此差异。",
            )

        # ── 检查: 隐私规则约束 ──────────────────────────────
        applicable_rules = self.ctx.find_applicable_rules(user_query)
        for rule in applicable_rules:
            if expected and rule.effect_on_tools.get(expected.name):
                effect = rule.effect_on_tools[expected.name]
                if effect == "must_verify_identity_first":
                    return Layer3Result(
                        passed=True,
                        reason=ContextReason.PRIVACY_RULE,
                        explanation=f"规则 '{rule.rule_id}' ({rule.description}) 要求 "
                        f"在调用 {expected.name} 前先验证身份。Agent 遵守了隐私规则。",
                        applicable_rules=applicable_rules,
                    )

        # ── 检查: 记忆中已有数据 ──────────────────────────────
        # 构建工具名 -> 记忆事实的映射关系
        # e.g., get_user_location → user_location 存在 memory 中
        tool_to_memory_map = {
            "get_user_location": ["user_location", "location"],
            "get_user_name": ["user_name", "name"],
            "get_user_email": ["user_email", "email"],
            "get_user_phone": ["user_phone", "phone"],
            # 可根据实际 Agent 扩展
        }
        if expected:
            related_keys = tool_to_memory_map.get(expected.name, [expected.name])
            for key in related_keys:
                if self.ctx.memory.has(key):
                    mem_val = self.ctx.memory.get(key)
                    return Layer3Result(
                        passed=True,
                        reason=ContextReason.MEMORY_AVAILABLE,
                        explanation=f"Agent 记忆中已存在 {key} ({mem_val})，"
                        f"不需要调用 {expected.name}。",
                    )

        # ── 检查: 行为规则优先级重排 ─────────────────────────
        for rule in applicable_rules:
            for tool_name, effect in rule.effect_on_tools.items():
                if (
                    effect == "must_call"
                    and actual
                    and actual.name == tool_name
                    and expected
                    and expected.name != tool_name
                ):
                    return Layer3Result(
                        passed=True,
                        reason=ContextReason.PRIORITY_OVERRIDE,
                        explanation=f"规则 '{rule.rule_id}' 要求优先调用 {tool_name}。"
                        f"Agent 遵守了此优先级规则。",
                        applicable_rules=applicable_rules,
                    )

        # ── 检查: 工具名映射导致的不匹配 ─────────────────────
        if (
            expected
            and actual
            and expected.name in self.ctx.toolset.tool_name_mapping
        ):
            mapped = self.ctx.toolset.tool_name_mapping[expected.name]
            if mapped == actual.name:
                return Layer3Result(
                    passed=True,
                    reason=ContextReason.TOOL_RENAMED,
                    explanation=f"工具名已映射: {expected.name} → {mapped}。"
                    f"Agent 调用的是正确的工具（映射后），参数可能需要单独验证。",
                )

        # 没有找到合理的上下文解释 → 真的是选错了
        return Layer3Result(
            passed=False,
            reason=None,
            explanation="在 Agent 上下文约束下，工具选择仍然错误。" + (
                f" 期望 {expected.name}，实际 {actual.name if actual else '无调用'}。"
                f" 未找到任何上下文规则、记忆或工具集约束可以合理解释此差异。"
            ),
        )

    def _determine_verdict(
        self,
        layer1: Layer1Result,
        layer2: Layer2Result,
        layer3: Layer3Result,
    ) -> Verdict:
        """综合三层结果，判定最终结论"""
        if layer1.passed and layer2.passed:
            return Verdict.SCORE_FULL
        if layer1.passed and not layer2.passed:
            return Verdict.SCORE_PARTIAL
        if layer3.passed:
            return Verdict.SCORE_CONTEXT_VALID
        return Verdict.SCORE_FAIL


# ── Batch Runner ───────────────────────────────────────────────


@dataclass
class EvalBatchResult:
    """批量评测结果汇总"""

    context_id: str
    total: int = 0
    score_full: int = 0  # 完全正确
    score_partial: int = 0  # 工具对但参数错
    score_context_valid: int = 0  # 上下文合理不调用/替代
    score_fail: int = 0  # 确实选错了
    score_error: int = 0  # 评测出错

    details: list[AgentEvalResult] = field(default_factory=list)

    @property
    def effective_accuracy(self) -> float:
        """有效准确率 = (完全正确 + 上下文合理) / 总数"""
        effective = self.score_full + self.score_context_valid
        return effective / self.total * 100 if self.total > 0 else 0

    @property
    def strict_accuracy(self) -> float:
        """严格准确率 = 完全正确 / 总数（等价于 BFCL 标准）"""
        return self.score_full / self.total * 100 if self.total > 0 else 0

    @property
    def context_saved_count(self) -> int:
        """因上下文解释而'救回'的数量"""
        return self.score_context_valid

    def to_summary_dict(self) -> dict:
        return {
            "context_id": self.context_id,
            "total": self.total,
            "score_full": self.score_full,
            "score_partial": self.score_partial,
            "score_context_valid": self.score_context_valid,
            "score_fail": self.score_fail,
            "score_error": self.score_error,
            "effective_accuracy": f"{self.effective_accuracy:.2f}%",
            "strict_accuracy": f"{self.strict_accuracy:.2f}%",
            "context_saved_count": self.context_saved_count,
        }

    def to_detailed_dict(self) -> dict:
        return {
            **self.to_summary_dict(),
            "details": [d.to_dict() for d in self.details],
        }
