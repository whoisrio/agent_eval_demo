"""
Shell Agent Eval Runner — 用你的 Agent 跑 shell agent 评测集

所有任务都可以通过 bash/shell 解决，不需要联网。
用于评测 Agent 的 tool calling 能力和效率。

使用方式:
  PYTHONPATH=. uv run python app/evals/shell_eval_runner.py --agent react --limit 10
  PYTHONPATH=. uv run python app/evals/shell_eval_runner.py --agent react --category calculation
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()


# ── Score ───────────────────────────────────────────────────────


def score_answer(predicted: str, expected: str) -> dict:
    """对 Agent 输出评分。

    支持两种 expected 模式:
      - 精确值: "5758" → 从 Agent 输出中提取关键数值/字符串比对
      - 动态值: "基于实际环境" → 只看 Agent 是否执行了工具，不验具体值
    """
    pred = predicted.strip().lower()
    exp = expected.strip().lower()

    if exp in ("基于实际环境", "基于实际时间", "基于实际日期", "基于实际生成"):
        if pred and "error" not in pred and "出错" not in pred:
            return {"match": True, "type": "dynamic", "predicted": predicted}
        return {"match": False, "type": "dynamic_fail", "predicted": predicted}

    # 精确匹配：先尝试完整匹配，再尝试提取关键信息
    if pred == exp:
        return {"match": True, "type": "exact", "predicted": predicted, "expected": expected}

    # 数字匹配：从预测中提取所有数字，看是否包含 expected
    numbers = re.findall(r"[-+]?\d*\.?\d+", pred)
    exp_num_match = re.match(r"^[-+]?\d*\.?\d+$", exp)
    if exp_num_match and numbers:
        exp_num = float(exp)
        for n in numbers:
            try:
                if abs(float(n) - exp_num) < 0.001:
                    return {"match": True, "type": "numeric", "predicted": predicted, "expected": expected}
            except ValueError:
                pass

    # 字符串包含：expected 是否在 predicted 中
    if len(exp) > 3 and exp in pred:
        return {"match": True, "type": "substring", "predicted": predicted, "expected": expected}

    # 逗号分隔列表匹配（如 "153,370,371,407"）
    if "," in exp:
        exp_parts = sorted(x.strip() for x in exp.split(","))
        pred_clean = pred.replace(" ", "").replace("，", ",")
        pred_nums = re.findall(r"\d+", pred_clean)
        if pred_nums:
            pred_sorted = sorted(pred_nums)
            if pred_sorted == exp_parts:
                return {"match": True, "type": "list_match", "predicted": predicted, "expected": expected}
            # 子集匹配
            if all(p in pred_nums for p in exp_parts):
                return {"match": True, "type": "list_subset", "predicted": predicted, "expected": expected}

    return {"match": False, "type": "exact", "predicted": predicted, "expected": expected}


# ── Runner ──────────────────────────────────────────────────────


def run_shell_eval(
    agent: Any,
    agent_name: str,
    limit: int | None = None,
    category: str | None = None,
    output_file: str | None = None,
) -> dict:
    """跑 shell agent 评测集。

    Args:
        agent: 已创建的 Agent (CompiledStateGraph)
        agent_name: Agent 名称
        limit: 最多跑多少题
        category: 只跑指定类别
        output_file: 结果保存路径

    Returns:
        评测汇总
    """
    from app.evals.shell_eval_dataset import load_dataset

    dataset = load_dataset()

    if category:
        dataset = dataset.filter(lambda x: x["category"] == category)
        print(f"过滤 category={category}: {len(dataset)} 题")

    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    print(f"\n{'='*60}")
    print(f"Shell Agent Eval: {agent_name}")
    print(f"共 {len(dataset)} 题\n")

    results = []
    correct = 0
    score_types: dict[str, list[int]] = {}

    log_dir = Path(__file__).parent.parent.parent / "logs" / "shell_eval"
    log_dir.mkdir(parents=True, exist_ok=True)

    for i, task in enumerate(dataset):
        task_id = task["task_id"]
        question = task["question"]
        expected = task["expected"]
        task_level = task["level"]
        hint = task.get("hint_shell", "")
        cat = task["category"]

        print(f"[{i+1}/{len(dataset)}] {task_id} (Lv{task_level}, {cat})")
        print(f"  Q: {question}")
        if expected not in ("基于实际环境", "基于实际时间", "基于实际日期", "基于实际生成"):
            print(f"  Expected: {expected}")
        print()

        start = time.time()
        step = 0
        tool_trace = []
        last_output = ""

        try:
            for chunk in agent.stream(
                {"messages": [{"role": "user", "content": question}]},
                stream_mode="updates",
            ):
                for node_name, update in chunk.items():
                    if update is None:
                        continue
                    msgs = update.get("messages", [])
                    for msg in msgs:
                        msg_type = getattr(msg, "type", "?")
                        content = str(getattr(msg, "content", ""))
                        tools = getattr(msg, "tool_calls", None)

                        if tools:
                            for tc in tools:
                                step += 1
                                args_str = json.dumps(tc["args"], ensure_ascii=False)
                                print(f"  [{step}] 🔧 {tc['name']}({args_str})")
                                tool_trace.append({"tool": tc["name"], "args": tc["args"]})
                            if content.strip():
                                print(f"       💭 {content.strip()[:200]}")
                        elif msg_type == "tool":
                            print(f"       ← {content.strip()[:300]}")
                        elif msg_type == "ai" and content.strip():
                            last_output = content.strip()
                            print(f"       💬 {content.strip()}")

            elapsed = time.time() - start

        except Exception as e:
            elapsed = time.time() - start
            print(f"  ❌ ERROR ({elapsed:.1f}s): {e}")
            results.append({
                "task_id": task_id, "level": task_level, "category": cat,
                "question": question, "expected": expected,
                "predicted": f"ERROR: {e}", "match": False,
                "elapsed": elapsed, "tool_trace": tool_trace, "steps": step,
            })
            continue

        # 评分
        score = score_answer(last_output, expected)

        if score["match"]:
            correct += 1
            symbol = "✅"
        else:
            symbol = "❌"

        stype = score["type"]
        if stype not in score_types:
            score_types[stype] = [0, 0]
        score_types[stype][int(score["match"])] += 1

        print(f"  {symbol} ({elapsed:.1f}s, {step} steps)")
        print()

        results.append({
            "task_id": task_id,
            "level": task_level,
            "category": cat,
            "question": question,
            "expected": expected,
            "predicted": last_output,
            "match": score["match"],
            "score_type": score["type"],
            "elapsed": elapsed,
            "tool_trace": tool_trace,
            "steps": step,
        })

    # 汇总
    total = len(dataset)
    acc = correct / total * 100 if total else 0

    summary = {
        "agent": agent_name,
        "total": total,
        "correct": correct,
        "accuracy": f"{acc:.1f}%",
        "avg_time": f"{sum(r['elapsed'] for r in results)/total:.1f}s" if total else "0s",
        "avg_steps": f"{sum(r['steps'] for r in results)/total:.1f}" if total else "0",
        "score_breakdown": {
            stype: {"total": counts[0] + counts[1], "correct": counts[1]}
            for stype, counts in sorted(score_types.items())
        },
        "by_category": {},
        "by_level": {},
    }

    for cat in sorted(set(r["category"] for r in results)):
        cr = [r for r in results if r["category"] == cat]
        summary["by_category"][cat] = {
            "total": len(cr),
            "correct": sum(1 for r in cr if r["match"]),
            "accuracy": f"{sum(1 for r in cr if r['match'])/len(cr)*100:.1f}%",
        }

    for lv in sorted(set(r["level"] for r in results)):
        lr = [r for r in results if r["level"] == lv]
        summary["by_level"][str(lv)] = {
            "total": len(lr),
            "correct": sum(1 for r in lr if r["match"]),
            "accuracy": f"{sum(1 for r in lr if r['match'])/len(lr)*100:.1f}%",
        }

    print(f"\n{'='*60}")
    print(f"评测结果: {agent_name}")
    print(f"{'='*60}")
    print(f"  总题数: {total}  |  正确: {correct}  |  准确率: {acc:.1f}%")
    print(f"  平均耗时: {summary['avg_time']}  |  平均步骤: {summary['avg_steps']}")
    print(f"\n  评分明细:")
    for stype, counts in sorted(score_types.items()):
        total = counts[0] + counts[1]
        print(f"    {stype}: {counts[1]}/{total}")
    print(f"\n  按类别:")
    for cat, stat in summary["by_category"].items():
        print(f"    {cat}: {stat['correct']}/{stat['total']} ({stat['accuracy']})")
    print(f"\n  按难度:")
    for lv, stat in summary["by_level"].items():
        print(f"    Level {lv}: {stat['correct']}/{stat['total']} ({stat['accuracy']})")

    # 失败案例
    failed = [r for r in results if not r["match"]]
    if failed:
        print(f"\n  失败案例:")
        for r in failed:
            print(f"  - {r['task_id']}: Q={r['question'][:60]}...")
            print(f"    Expected: {r['expected']}")
            print(f"    Got:      {r['predicted'][:100]}")

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"shell_{agent_name}_{timestamp}.json"
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  日志: {log_file}")

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False, default=str)

    return summary


# ── CLI ────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Shell Agent Eval Runner")
    parser.add_argument("--agent", "-a", default="react", choices=["react", "rag"],
                        help="Agent 类型")
    parser.add_argument("--limit", "-l", type=int, default=5)
    parser.add_argument("--category", "-c", type=str, default=None,
                        choices=["calculation", "file_search", "text_processing", "system_info"],
                        help="只跑指定类别")
    parser.add_argument("--output", "-o", type=str, default=None)
    args = parser.parse_args()

    if args.agent == "react":
        from app.agent import create_react_agent
        agent = create_react_agent()
    else:
        from app.agent import create_rag_agent
        agent = create_rag_agent()

    run_shell_eval(
        agent=agent,
        agent_name=args.agent,
        limit=args.limit,
        category=args.category,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
