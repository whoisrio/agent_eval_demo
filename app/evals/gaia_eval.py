"""
GAIA Agent Eval — 用你的 Agent 跑 GAIA benchmark

GAIA (General AI Assistants) 是 Meta/HuggingFace 发布的 Agent 评测集。
每个任务是一个自然语言问题，Agent 需要多步推理 + 多工具配合才能解决。

评分方式: 只看最终答案字符串是否匹配，不限制 Agent 使用什么工具。

使用方式:
  uv run python app/evals/gaia_eval.py --agent react --limit 10
  uv run python app/evals/gaia_eval.py --agent rag --limit 5
  uv run python app/evals/gaia_eval.py --agent react --limit 10 --output results.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# ── Answer extraction ──────────────────────────────────────────


def extract_final_answer(agent_result: dict) -> str:
    """从 Agent 的 invoke 结果中提取最终回答文本"""
    messages = agent_result.get("messages", [])
    # 找最后一条 assistant 消息（不含 tool_calls 的）
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content:
            if not (hasattr(msg, "tool_calls") and msg.tool_calls):
                return str(msg.content).strip()
    return ""


def extract_tool_trace(agent_result: dict) -> list[dict]:
    """提取 Agent 的工具调用轨迹"""
    messages = agent_result.get("messages", [])
    trace = []
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                trace.append({
                    "tool": tc.get("name", "unknown"),
                    "args": tc.get("args", {}),
                })
    return trace


# ── Answer match ────────────────────────────────────────────────


def exact_match(predicted: str, expected: str) -> bool:
    """精确匹配（GAIA 官方评分方式）"""
    pred = predicted.strip().lower()
    exp = expected.strip().lower()
    return pred == exp


def fuzzy_match(predicted: str, expected: str) -> bool:
    """宽松匹配：忽略标点、多余空格"""
    import re
    pred = re.sub(r"[^\w\s]", "", predicted.strip().lower())
    exp = re.sub(r"[^\w\s]", "", expected.strip().lower())
    pred = " ".join(pred.split())
    exp = " ".join(exp.split())
    return pred == exp


# ── Main eval loop ─────────────────────────────────────────────


def run_gaia_eval(
    agent: Any,
    agent_name: str,
    limit: int = 10,
    level: int | None = None,
    output_file: str | None = None,
) -> dict:
    """用指定 Agent 跑 GAIA validation set。

    Args:
        agent: 已创建的 Agent 实例（CompiledStateGraph）
        agent_name: Agent 名称（用于日志）
        limit: 最多跑多少题
        level: 可选，只跑指定难度的题（1/2/3）
        output_file: 结果保存路径

    Returns:
        评测汇总字典
    """
    from datasets import load_dataset

    print(f"\n{'='*60}")
    print(f"GAIA Agent Eval: {agent_name}")
    print(f"{'='*60}")

    # 加载 GAIA validation set
    print("加载 GAIA validation set...")
    gaia = load_dataset("gaia-benchmark/GAIA", "2023_all", split="validation")

    if level:
        gaia = gaia.filter(lambda x: x["Level"] == level)
        print(f"  过滤 Level={level}: {len(gaia)} 题")

    tasks = gaia.select(range(min(limit, len(gaia))))
    print(f"  共 {len(tasks)} 题\n")

    results = []
    correct_exact = 0
    correct_fuzzy = 0
    total_tokens = 0

    log_dir = Path(__file__).parent.parent.parent / "logs" / "gaia"
    log_dir.mkdir(parents=True, exist_ok=True)

    for i, task in enumerate(tasks):
        task_id = task["task_id"]
        question = task["Question"]
        expected = task["Final answer"]
        task_level = task.get("Level", "?")

        print(f"\n{'─'*60}")
        print(f"[{i+1}/{len(tasks)}] {task_id} (Level {task_level})")
        print(f"Q: {question[:150]}{'...' if len(question) > 150 else ''}")
        print(f"Expected: {expected}")
        print(f"{'─'*60}")
        start = time.time()

        # 流式执行，实时打印每一步
        step = 0
        all_messages = []
        tool_trace = []
        final_output = ""
        try:
            for chunk in agent.stream(
                {"messages": [{"role": "user", "content": question}]},
                stream_mode="updates",
            ):
                for node_name, update in chunk.items():
                    if update is None:
                        continue
                    msgs = update.get("messages", [])
                    if not msgs:
                        continue
                    for msg in msgs:
                        all_messages.append(msg)
                        msg_type = getattr(msg, "type", "?")
                        msg_content = str(getattr(msg, "content", ""))
                        msg_tools = getattr(msg, "tool_calls", None)

                        if msg_tools:
                            # AI 调用了工具
                            for tc in msg_tools:
                                step += 1
                                print(f"  [{step}] 🔧 {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
                                tool_trace.append({"tool": tc["name"], "args": tc["args"]})
                            # 同时有 thinking 内容也打出来
                            if msg_content and msg_content.strip():
                                print(f"       💭 {msg_content.strip()}")
                        elif msg_type == "tool":
                            # 工具返回结果 — 完整输出
                            print(f"       ← {msg_content.strip()}")
                        elif msg_type == "ai" and msg_content.strip():
                            # AI 的纯文本输出 — 完整输出
                            final_output = msg_content.strip()
                            print(f"       💬 {msg_content.strip()}")

            elapsed = time.time() - start
            print(f"  ⏱ {elapsed:.1f}s, {step} tool calls")
        except Exception as e:
            elapsed = time.time() - start
            print(f"  ❌ ERROR ({elapsed:.1f}s): {e}")
            results.append({
                "task_id": task_id, "level": task_level,
                "question": question, "expected": expected,
                "predicted": f"ERROR: {e}", "exact_match": False,
                "fuzzy_match": False, "elapsed": elapsed, "tool_trace": [],
            })
            continue

        # 提取最终答案（优先用流式捕获的 final_output）
        predicted = final_output or extract_final_answer({"messages": all_messages})
        em = exact_match(predicted, expected)
        fm = fuzzy_match(predicted, expected)

        if em:
            correct_exact += 1
            symbol = "●"
        elif fm:
            correct_fuzzy += 1
            symbol = "◐"
        else:
            symbol = "○"

        print(f"  {symbol} {predicted[:100]}{'...' if len(predicted) > 100 else ''} [{'= exact' if em else '≈ fuzzy' if fm else '≠ miss'}]")

        results.append({
            "task_id": task_id,
            "level": task_level,
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "exact_match": em,
            "fuzzy_match": fm,
            "elapsed": elapsed,
            "tool_trace": tool_trace,
        })

    # 汇总
    total = len(tasks)
    acc_exact = correct_exact / total * 100 if total else 0
    acc_fuzzy = (correct_exact + correct_fuzzy) / total * 100 if total else 0

    summary = {
        "agent": agent_name,
        "total": total,
        "correct_exact": correct_exact,
        "correct_fuzzy": correct_fuzzy,
        "accuracy_exact": f"{acc_exact:.1f}%",
        "accuracy_fuzzy": f"{acc_fuzzy:.1f}%",
        "avg_time": f"{sum(r['elapsed'] for r in results)/total:.1f}s" if total else "0s",
        "by_level": {},
    }

    # 按难度统计
    for lv in sorted(set(r["level"] for r in results)):
        level_results = [r for r in results if r["level"] == lv]
        lv_total = len(level_results)
        lv_ok = sum(1 for r in level_results if r["exact_match"])
        summary["by_level"][str(lv)] = {
            "total": lv_total,
            "correct": lv_ok,
            "accuracy": f"{lv_ok/lv_total*100:.1f}%" if lv_total else "0%",
        }

    print(f"\n{'='*60}")
    print(f"GAIA 评测结果: {agent_name}")
    print(f"{'='*60}")
    print(f"  总题数: {total}")
    print(f"  精确匹配: {correct_exact} ({acc_exact:.1f}%)")
    print(f"  宽松匹配: +{correct_fuzzy} (合计 {acc_fuzzy:.1f}%)")
    for lv, stat in summary["by_level"].items():
        print(f"  Level {lv}: {stat['correct']}/{stat['total']} ({stat['accuracy']})")
    print(f"  平均耗时: {summary['avg_time']}")

    # 失败案例
    failed = [r for r in results if not r["exact_match"]]
    if failed:
        print(f"\n  失败案例 ({len(failed)} 条):")
        for r in failed[:5]:
            print(f"  - {r['task_id']}:")
            print(f"    Q: {r['question'][:100]}...")
            print(f"    Expected: {r['expected'][:80]}")
            print(f"    Got:      {r['predicted'][:80]}")

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"gaia_{agent_name}_{timestamp}.json"
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  日志已保存: {log_file}")

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False, default=str)

    return summary


# ── CLI ────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="GAIA Agent Eval — 用你的 Agent 跑 GAIA")
    parser.add_argument("--agent", "-a", type=str, default="react",
                        choices=["react", "rag"],
                        help="Agent 类型: react 或 rag")
    parser.add_argument("--limit", "-l", type=int, default=10,
                        help="最多跑多少题")
    parser.add_argument("--level", type=int, default=None,
                        choices=[1, 2, 3],
                        help="只跑指定难度 Level")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="结果保存路径")
    args = parser.parse_args()

    print(f"Agent: {args.agent}")
    print(f"Limit: {args.limit}")
    if args.level:
        print(f"Level: {args.level}")

    # 创建 Agent
    if args.agent == "react":
        from app.agent import create_react_agent
        agent = create_react_agent()
    else:
        from app.agent import create_rag_agent
        agent = create_rag_agent()

    run_gaia_eval(
        agent=agent,
        agent_name=args.agent,
        limit=args.limit,
        level=args.level,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
