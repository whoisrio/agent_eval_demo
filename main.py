"""
BFCL x DeepAgent 评测脚本

继承 BFCL (Berkeley Function Calling Leaderboard) 评测集，
评测 DeepAgent 调用 tools 的能力。

两种评测模式:
  1. 标准 BFCL 评测 (默认):
     裸模型 tool calling 能力评测，等价于 BFCL leaderboard 的评测方式。
     python main.py --category simple_python --limit 5

  2. Agent 上下文评测 (--agent-eval):
     在 Agent 上下文约束下评测 tool calling。
     可指定 Agent 配置文件，模拟真实的 Agent 环境（prompt + memory + toolset）。
     python main.py --agent-eval --agent-config agent_configs/strict_privacy.yaml

配合 Mock 模式验证框架逻辑:
  在 .env 中设置 MOCK_MODE=true，不需要真实 LLM API 即可跑通全流程。

用法:
  python main.py                    # 运行 simple_python 评测（默认）
  python main.py --category simple_python --limit 5
  python main.py --category all --model openai:gpt-4o-mini
  python main.py --category parallel
  python main.py --category multiple
  python main.py --list-categories  # 列出所有可用评测类别
  python main.py --agent-eval --agent-config agent_configs/strict_privacy.yaml
  python main.py --agent-eval --compare  # 对比所有内置 Agent 配置

前提:
  1. 在 .env 中设置 OPENAI_API_KEY 和 OPENAI_BASE_URL
  2. 已安装依赖: uv pip install deepagents langchain-openai python-dotenv bfcl-eval pyyaml
"""

import json
import argparse
import time
import os
from pathlib import Path
from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage

# BFCL imports
from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry
from bfcl_eval.constants.category_mapping import ALL_CATEGORIES, TEST_COLLECTION_MAPPING
from bfcl_eval.constants.enums import Language
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.constants.eval_config import PROMPT_PATH
from bfcl_eval.model_handler.utils import convert_to_tool
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.utils import is_function_calling_format_output

load_dotenv()

# LangChain 的 ChatOpenAI 读取 OPENAI_API_BASE，不是 OPENAI_BASE_URL。
# 这里做兼容处理: 用户只需配置 OPENAI_BASE_URL，内部自动同步。
if os.getenv("OPENAI_BASE_URL") and not os.getenv("OPENAI_API_BASE"):
    os.environ["OPENAI_API_BASE"] = os.getenv("OPENAI_BASE_URL")

# 自动补全 provider 前缀: 如果 EVAL_MODEL 没有 provider: 格式，
# 且用户配置了 OpenAI 兼容的 API，则自动加 openai: 前缀。
_EVAL_MODEL = os.getenv("EVAL_MODEL", "openai:gpt-4o-mini")
if ":" not in _EVAL_MODEL and os.getenv("OPENAI_BASE_URL"):
    _EVAL_MODEL = f"openai:{_EVAL_MODEL}"
    os.environ["EVAL_MODEL"] = _EVAL_MODEL


def resolve_model(model_str: str):
    """解析模型字符串为 BaseChatModel 实例。

    关键: deepagents 使用 openai: 前缀时会走 OpenAI Responses API，
    但大部分兼容服务只支持 Chat Completions API。
    当配置了 OPENAI_BASE_URL 时，直接构造 ChatOpenAI 实例走 chat completions 路线。
    """
    from langchain_openai import ChatOpenAI
    from langchain_core.language_models import BaseChatModel

    if isinstance(model_str, BaseChatModel):
        return model_str

    provider, _, model_name = model_str.partition(":")

    if provider == "openai" and os.getenv("OPENAI_BASE_URL"):
        return ChatOpenAI(
            model=model_name,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_api_base=os.getenv("OPENAI_API_BASE"),
            temperature=0,
        )

    # 其他 provider（anthropic 等）或没配 base_url 时走原有逻辑
    return model_str


def parse_category(category: str) -> list[str]:
    """解析评测类别，支持 'all' 等分组名"""
    if category in TEST_COLLECTION_MAPPING:
        return TEST_COLLECTION_MAPPING[category]
    elif category in ALL_CATEGORIES:
        return [category]
    else:
        raise ValueError(f"未知评测类别: {category}")


def convert_bfcl_functions_to_openai_tools(functions: list[dict]) -> list[dict]:
    """将 BFCL 的函数定义转换为 OpenAI tool 格式"""
    return convert_to_tool(functions, GORILLA_TO_OPENAPI, ModelStyle.OPENAI_RESPONSES)


def run_deepagent_with_tools(
    model: str,
    bfcl_tools: list[dict],
    user_messages: list[list[dict]],
    system_prompt: str = "You are a helpful assistant. Use the provided tools to answer the user's question.",
) -> list[dict]:
    """
    直接调用 OpenAI Chat Completions API 进行 tool calling。

    不经过 deepagents（避免内置工具干扰），
    不经过 langchain bind_tools（避免格式转换问题），
    直接用 openai SDK 构造请求。

    Args:
        model: 模型标识符，如 'openai:minimax-m2.7'
        bfcl_tools: 已转换的 OpenAI tool 格式定义
        user_messages: BFCL 格式的 question 字段
        system_prompt: 系统提示词

    Returns:
        (tool_calls, trace) 元组:
          - tool_calls: [{function_name: {params}}, ...]
          - trace: 请求/响应完整日志 (model interactions)
    """
    import json as _json
    from openai import OpenAI

    _, _, model_name = model.partition(":")

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

    # 构建消息
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    first_turn = user_messages[0]
    for msg in first_turn:
        if msg["role"] == "user":
            messages.append({"role": "user", "content": msg["content"]})

    # 转换为 OpenAI 标准嵌套格式
    tools = []
    for t in bfcl_tools:
        tools.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("parameters", {}),
            },
        })

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        tools=tools,
        temperature=0,
    )

    # 提取 tool calls
    tool_calls = []
    choice = response.choices[0]
    if choice.message.tool_calls:
        for tc in choice.message.tool_calls:
            args = _json.loads(tc.function.arguments)
            tool_calls.append({tc.function.name: args})

    # 构建模型交互 trace (请求+响应完整记录)
    trace = {
        "request": {
            "model": model_name,
            "messages": messages,
            "tool_count": len(tools),
            "tools": tools,
            "temperature": 0,
        },
        "response": {
            "id": response.id,
            "model": response.model,
            "finish_reason": choice.finish_reason,
            "message": {
                "role": choice.message.role,
                "content": choice.message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in (choice.message.tool_calls or [])
                ],
            },
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
                "completion_tokens": response.usage.completion_tokens if response.usage else None,
                "total_tokens": response.usage.total_tokens if response.usage else None,
            },
        },
    }

    return tool_calls, trace


def evaluate_single_entry(
    model: str,
    entry: dict,
    ground_truth_entry: dict,
    test_category: str,
) -> dict:
    """
    评测单条 BFCL 测试用例。

    Returns:
        评测结果字典，包含 valid 和可能的错误信息
    """
    entry_id = entry["id"]
    functions = entry["function"]
    question = entry["question"]

    # 1. 转换工具格式
    openai_tools = convert_bfcl_functions_to_openai_tools(functions)

    # 2. 运行 deepagent 获取 tool calls
    try:
        model_output, _trace = run_deepagent_with_tools(
            model=model,
            bfcl_tools=openai_tools,
            user_messages=question,
        )
    except Exception as e:
        return {
            "id": entry_id,
            "valid": False,
            "error": [f"DeepAgent 运行出错: {str(e)}"],
            "error_type": "deepagent:runtime_error",
        }

    # 3. 检查输出格式
    if not is_function_calling_format_output(model_output):
        return {
            "id": entry_id,
            "valid": False,
            "error": [f"模型输出格式不正确: {model_output}"],
            "error_type": "format:invalid_output",
            "model_output": model_output,
        }

    # 4. 使用 BFCL AST checker 评测
    ground_truth = ground_truth_entry["ground_truth"]
    language = Language.PYTHON  # 默认使用 Python

    checker_result = ast_checker(
        func_description=functions,
        model_output=model_output,
        possible_answer=ground_truth,
        language=language,
        test_category=test_category,
        model_name=model,
    )

    checker_result["id"] = entry_id
    return checker_result


def run_eval(
    model: str = "openai:gpt-4o-mini",
    categories: list[str] | None = None,
    limit: int | None = None,
) -> dict:
    """
    运行完整的 BFCL 评测。

    Args:
        model: 模型标识符
        categories: 评测类别列表
        limit: 每个类别最多评测的条目数

    Returns:
        评测结果汇总
    """
    if categories is None:
        categories = ["simple_python"]

    all_results = []
    total_correct = 0
    total_count = 0
    category_stats = {}

    for category in categories:
        print(f"\n{'='*60}")
        print(f"正在评测类别: {category}")
        print(f"{'='*60}")

        try:
            entries = load_dataset_entry(category)
            ground_truth = load_ground_truth_entry(category)
        except FileNotFoundError as e:
            print(f"  跳过 {category}: {e}")
            continue

        # 对齐条目
        gt_map = {gt["id"]: gt for gt in ground_truth}
        entries = [e for e in entries if e["id"] in gt_map]

        if limit:
            entries = entries[:limit]

        category_correct = 0
        category_total = len(entries)

        print(f"  共 {category_total} 条测试用例\n")

        for i, entry in enumerate(entries):
            entry_id = entry["id"]
            gt_entry = gt_map[entry_id]

            print(f"  [{i+1}/{category_total}] {entry_id} ...", end=" ", flush=True)
            start_time = time.time()

            result = evaluate_single_entry(
                model=model,
                entry=entry,
                ground_truth_entry=gt_entry,
                test_category=category,
            )

            elapsed = time.time() - start_time

            if result.get("valid"):
                print(f"OK ({elapsed:.1f}s)")
                category_correct += 1
            else:
                error_type = result.get("error_type", "unknown")
                print(f"FAIL ({elapsed:.1f}s) - {error_type}")
                all_results.append(result)

        total_correct += category_correct
        total_count += category_total

        accuracy = category_correct / category_total * 100 if category_total > 0 else 0
        category_stats[category] = {
            "correct": category_correct,
            "total": category_total,
            "accuracy": f"{accuracy:.2f}%",
        }

        print(f"\n  类别 {category} 准确率: {accuracy:.2f}% ({category_correct}/{category_total})")

    # 汇总
    overall_accuracy = total_correct / total_count * 100 if total_count > 0 else 0
    print(f"\n{'='*60}")
    print(f"评测完成")
    print(f"{'='*60}")
    print(f"模型: {model}")
    print(f"总准确率: {overall_accuracy:.2f}% ({total_correct}/{total_count})")
    print()
    for cat, stats in category_stats.items():
        print(f"  {cat}: {stats['accuracy']} ({stats['correct']}/{stats['total']})")

    # 输出错误详情
    if all_results:
        print(f"\n错误详情 ({len(all_results)} 条):")
        for r in all_results:
            print(f"  - {r['id']}: {r.get('error_type', 'unknown')}")
            if "error" in r:
                for err in r["error"]:
                    print(f"      {err}")

    return {
        "model": model,
        "overall_accuracy": overall_accuracy,
        "total_correct": total_correct,
        "total_count": total_count,
        "category_stats": category_stats,
        "errors": all_results,
    }


# ── Agent Context Eval Mode ───────────────────────────────────


def run_agent_context_eval(
    agent_config_path: str,
    model: str = "mock",
    categories: list[str] | None = None,
    limit: int | None = None,
    mock_mode: bool = True,
) -> dict:
    """
    在 Agent 上下文约束下评测 tool calling。

    流程:
      1. 加载 Agent 上下文配置
      2. 加载 BFCL 评测集
      3. 对每条任务:
         a. 注入 Agent 上下文（prompt + memory + toolset）
         b. 运行 Agent（或 mock agent）获取 tool calls
         c. 使用三层评测器判断
      4. 输出对比报告

    Args:
        agent_config_path: Agent 配置 YAML 文件路径
        model: 模型标识符（mock 模式忽略）
        categories: 评测类别列表
        limit: 每个类别最多评测条目数
        mock_mode: 是否使用 mock agent 模式
    """
    from app.agent_context import load_agent_context
    from app.agent_eval import AgentToolCallEvaluator, EvalBatchResult, Verdict
    from app.mock_runner import MockAgent, build_context_aware_mock, build_perfect_mock

    if categories is None:
        categories = ["simple_python"]

    # 1. 加载 Agent 上下文
    print(f"\n{'='*60}")
    print(f"Agent 上下文评测模式")
    print(f"{'='*60}")
    print(f"  Agent 配置: {agent_config_path}")
    print(f"  模型: {model}")
    print(f"  模式: {'Mock (框架验证)' if mock_mode else '真实 API'}")
    print(f"  评测类别: {categories}")
    print(f"  限制: {limit or '无限制'}")

    agent_ctx = load_agent_context(agent_config_path)
    evaluator = AgentToolCallEvaluator(agent_ctx)

    print(f"\n  Agent: {agent_ctx.context_id}")
    print(f"  System Prompt 长度: {len(agent_ctx.system_prompt)} 字符")
    if agent_ctx.toolset.allowed_tools:
        print(f"  允许工具: {agent_ctx.toolset.allowed_tools}")
    if agent_ctx.toolset.blocked_tools:
        print(f"  禁止工具: {agent_ctx.toolset.blocked_tools}")
    if agent_ctx.memory.facts:
        print(f"  记忆条目: {list(agent_ctx.memory.facts.keys())}")
    if agent_ctx.behavioral_rules:
        print(f"  行为规则: {[r.rule_id for r in agent_ctx.behavioral_rules]}")

    # 2. 创建 Mock/Runner
    if mock_mode:
        mock_agent = build_context_aware_mock(agent_ctx)
    else:
        mock_agent = None  # 使用真实 DeepAgent

    # 3. 遍历评测集
    all_results = EvalBatchResult(context_id=agent_ctx.context_id)

    # 初始化评测日志
    log_buffer: list[dict] = []
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)

    for category in categories:
        print(f"\n  类别: {category}")

        try:
            entries = load_dataset_entry(category)
            ground_truth = load_ground_truth_entry(category)
        except FileNotFoundError as e:
            print(f"    跳过: {e}")
            continue

        gt_map = {gt["id"]: gt for gt in ground_truth}
        entries = [e for e in entries if e["id"] in gt_map]

        if limit:
            entries = entries[:limit]

        for i, entry in enumerate(entries):
            entry_id = entry["id"]
            gt_entry = gt_map[entry_id]

            # 提取用户查询
            user_query = ""
            question = entry.get("question", [])
            if question and isinstance(question, list) and question:
                for msg in question[0]:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        user_query = msg.get("content", "")

            # 获取 Agent 可用的工具集
            bfcl_functions = entry.get("function", [])
            available_tools = agent_ctx.get_available_tools(bfcl_functions)

            # 运行 Agent（mock 或真实）
            start_time = time.time()

            if mock_mode:
                actual_tool_calls = mock_agent.run(entry, gt_entry)
                api_trace = None
            else:
                openai_tools = convert_bfcl_functions_to_openai_tools(available_tools)
                actual_tool_calls, api_trace = run_deepagent_with_tools(
                    model=model,
                    bfcl_tools=openai_tools,
                    user_messages=question,
                    system_prompt=agent_ctx.system_prompt,
                )

            elapsed = time.time() - start_time

            # 三层评测
            result = evaluator.evaluate(
                actual_tool_calls=actual_tool_calls,
                ground_truth=gt_entry.get("ground_truth", []),
                bfcl_functions=bfcl_functions,
                entry_id=entry_id,
                user_query=user_query,
            )
            result.elapsed_seconds = elapsed

            # 统计
            verdict = result.verdict
            if verdict == Verdict.SCORE_FULL:
                all_results.score_full += 1
                symbol = "●"
            elif verdict == Verdict.SCORE_PARTIAL:
                all_results.score_partial += 1
                symbol = "◐"
            elif verdict == Verdict.SCORE_CONTEXT_VALID:
                all_results.score_context_valid += 1
                symbol = "◌"
            elif verdict == Verdict.SCORE_ERROR:
                all_results.score_error += 1
                symbol = "✕"
            else:
                all_results.score_fail += 1
                symbol = "○"

            all_results.total += 1
            all_results.details.append(result)

            # 记录详细日志
            log_entry = result.to_dict()
            log_entry["user_query"] = user_query
            log_entry["ground_truth_raw"] = gt_entry.get("ground_truth", [])
            if api_trace:
                log_entry["model_interaction"] = api_trace
            log_buffer.append(log_entry)

            summary = result.to_summary()
            ctx_reason = (
                f" [{summary['context_reason']}]"
                if summary["context_reason"]
                else ""
            )
            print(
                f"    [{i+1}/{len(entries)}] {entry_id:20s} {symbol} "
                f"L1:{summary['layer1']} L2:{summary['layer2']} "
                f"L3:{summary['layer3']} → {verdict.value}{ctx_reason}"
                f" ({elapsed:.1f}s)"
            )

    # 4. 输出汇总
    print(f"\n{'='*60}")
    print(f"Agent 上下文评测结果汇总")
    print(f"{'='*60}")
    print(f"  Agent: {agent_ctx.context_id}")
    summary = all_results.to_summary_dict()
    print(f"  总条目: {summary['total']}")
    print(f"  ● 完全正确:       {summary['score_full']:>4}")
    print(f"  ◐ 工具对/参数错:  {summary['score_partial']:>4}")
    print(f"  ◌ 上下文合理:     {summary['score_context_valid']:>4}  ← Layer3 救回")
    print(f"  ○ 确实错误:       {summary['score_fail']:>4}")
    print(f"  ✕ 评测出错:       {summary['score_error']:>4}")
    print(f"  ─────────────────────")
    print(f"  严格准确率 (BFCL标准): {summary['strict_accuracy']}")
    print(f"  有效准确率 (含上下文): {summary['effective_accuracy']}")
    print(f"  上下文救回数:          {summary['context_saved_count']}")

    # 展示 context_valid 的详情
    context_saved = [
        d for d in all_results.details if d.verdict == Verdict.SCORE_CONTEXT_VALID
    ]
    if context_saved:
        print(f"\n  上下文合理跳过详情 ({len(context_saved)} 条):")
        for d in context_saved:
            l3 = d.layer3
            print(f"    - {d.entry_id}: [{l3.reason.value}] {l3.explanation}")

    # 保存评测日志
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{agent_ctx.context_id}_{timestamp}.json"
    log_data = {
        "eval_info": {
            "context_id": agent_ctx.context_id,
            "agent_config": str(agent_config_path),
            "model": model,
            "mock_mode": mock_mode,
            "categories": categories,
            "timestamp": timestamp,
        },
        "summary": all_results.to_summary_dict(),
        "details": log_buffer,
    }
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  日志已保存: {log_file}")

    return summary


def run_agent_eval_compare(
    models: list[str] | None = None,
    categories: list[str] | None = None,
    limit: int | None = None,
    mock_mode: bool = True,
    config_dir: str = "agent_configs",
) -> list[dict]:
    """
    对比多个 Agent 配置在同一评测集上的表现。

    自动扫描 agent_configs/ 目录下的所有 YAML 配置并逐一评测。
    """
    import glob

    config_dir_path = Path(config_dir)
    if not config_dir_path.is_absolute():
        config_dir_path = Path(__file__).parent / config_dir

    config_files = sorted(glob.glob(str(config_dir_path / "*.yaml")))

    if not config_files:
        print(f"未找到 Agent 配置文件: {config_dir_path}/*.yaml")
        return []

    all_summaries = []
    for cf in config_files:
        summary = run_agent_context_eval(
            agent_config_path=cf,
            model=models[0] if models else "mock",
            categories=categories,
            limit=limit,
            mock_mode=mock_mode,
        )
        all_summaries.append(summary)

    # 汇总对比表
    print(f"\n{'='*70}")
    print(f"Agent 配置对比总表")
    print(f"{'='*70}")
    print(f"{'Agent':<25} {'严格':>8} {'有效':>8} {'救回':>5} {'完全':>5} {'部分':>5} {'失败':>5}")
    print(f"{'-'*70}")
    for s in all_summaries:
        print(
            f"{s['context_id']:<25} "
            f"{s['strict_accuracy']:>8} "
            f"{s['effective_accuracy']:>8} "
            f"{s['context_saved_count']:>5} "
            f"{s['score_full']:>5} "
            f"{s['score_partial']:>5} "
            f"{s['score_fail']:>5}"
        )

    return all_summaries


def main():
    parser = argparse.ArgumentParser(
        description="BFCL x DeepAgent 评测脚本 - 评测 Agent 调用 tools 的能力"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=os.getenv("EVAL_MODEL", "openai:gpt-4o-mini"),
        help="模型标识符，可通过 .env 中 EVAL_MODEL 设置 (默认: openai:gpt-4o-mini)",
    )
    parser.add_argument(
        "--category", "-c",
        type=str,
        default="simple_python",
        help="评测类别，支持 'all', 'simple_python', 'parallel', 'multiple' 等 (默认: simple_python)",
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="每个类别最多评测的条目数",
    )
    parser.add_argument(
        "--list-categories",
        action="store_true",
        help="列出所有可用评测类别",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="输出结果到 JSON 文件",
    )
    # ── Agent 上下文评测参数 ──────────────────────────────
    parser.add_argument(
        "--agent-eval",
        action="store_true",
        help="启用 Agent 上下文评测模式（三层评测）",
    )
    parser.add_argument(
        "--agent-config",
        type=str,
        default=None,
        help="Agent 配置文件路径 (YAML)，如 agent_configs/strict_privacy.yaml",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="对比所有内置 Agent 配置（需配合 --agent-eval）",
    )
    parser.add_argument(
        "--no-mock",
        action="store_true",
        help="禁用 mock 模式，使用真实 LLM API",
    )

    args = parser.parse_args()

    # 判断是否使用 mock 模式
    mock_mode = not args.no_mock
    if mock_mode:
        env_mock = os.getenv("MOCK_MODE", "true").lower()
        mock_mode = env_mock in ("true", "1", "yes")

    if args.list_categories:
        print("可用评测类别:")
        print()
        print("  分组 (group):")
        for group, cats in TEST_COLLECTION_MAPPING.items():
            print(f"    {group}: {cats}")
        print()
        print("  单类别 (single):")
        for cat in ALL_CATEGORIES:
            print(f"    {cat}")
        return

    categories = parse_category(args.category)
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    print(f"评测类别: {categories}")
    print(f"模型: {args.model}")
    print(f"API Base URL: {base_url}")
    print(f"限制: {args.limit or '无限制'}")
    print(f"Mock 模式: {mock_mode}")

    # ── Agent 上下文评测模式 ──────────────────────────────────
    if args.agent_eval:
        if args.compare:
            results = run_agent_eval_compare(
                models=[args.model],
                categories=categories,
                limit=args.limit,
                mock_mode=mock_mode,
            )
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print(f"\n对比结果已保存到: {args.output}")
        elif args.agent_config:
            result = run_agent_context_eval(
                agent_config_path=args.agent_config,
                model=args.model,
                categories=categories,
                limit=args.limit,
                mock_mode=mock_mode,
            )
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"\n结果已保存到: {args.output}")
        else:
            print("\n错误: --agent-eval 需要指定 --agent-config 或 --compare")
            print("  示例: python main.py --agent-eval --agent-config agent_configs/strict_privacy.yaml")
            print("  示例: python main.py --agent-eval --compare")
        return

    # ── 标准 BFCL 评测模式 ────────────────────────────────────
    result = run_eval(
        model=args.model,
        categories=categories,
        limit=args.limit,
    )

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n结果已保存到: {args.output}")


if __name__ == "__main__":
    main()