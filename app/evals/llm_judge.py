"""
LLM-as-Judge — 用你的模型评测 Agent 轨迹

不依赖 agentevals 的 structured output，
直接用纯文本 JSON prompt，兼容所有 OpenAI 兼容 API。
"""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def trajectory_judge(
    messages: list[dict],
    model_name: str | None = None,
) -> dict:
    """用 LLM 评测一条 Agent 轨迹。

    Args:
        messages: Agent 的对话轨迹（OpenAI 格式 messages 列表）
        model_name: 评测用的模型，默认用 .env 里的 EVAL_MODEL

    Returns:
        {"score": 0.85, "reasoning": "...", "raw_response": "..."}
    """
    if model_name is None:
        model_name = os.getenv("EVAL_MODEL", "gpt-4o-mini")
    if ":" in model_name:
        _, _, model_name = model_name.partition(":")

    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_BASE_URL"),
        temperature=0,
    )

    # 格式化轨迹为可读文本
    trace_text = _format_trace(messages)

    prompt = f"""You are an expert evaluator of AI agent behavior.
Your task is to grade the accuracy and efficiency of an AI agent's trajectory.

<Rubric>
An accurate trajectory:
- Uses the right tool for each step
- Is efficient (minimal unnecessary tool calls)
- Makes logical sense between steps
- Reaches the correct answer
</Rubric>

Score from 0.0 (completely wrong) to 1.0 (perfect).
Respond ONLY with a JSON object: {{"score": 0.8, "reasoning": "..."}}

<Trajectory>
{trace_text}
</Trajectory>

JSON response:"""

    resp = llm.invoke(prompt)
    raw = resp.content.strip()

    # 解析 JSON
    try:
        # 去掉可能的 markdown 包裹
        for wrapper in ["```json", "```"]:
            if wrapper in raw:
                raw = raw.split(wrapper, 1)[1].split("```", 1)[0].strip()
        result = json.loads(raw)
        return {
            "score": float(result.get("score", 0)),
            "reasoning": str(result.get("reasoning", "")),
            "raw_response": raw,
        }
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        return {
            "score": -1,
            "reasoning": f"解析失败: {e}",
            "raw_response": raw,
        }


def _format_trace(messages: list[dict]) -> str:
    """将 messages 列表格式化为可读轨迹文本。"""
    lines = []
    for i, msg in enumerate(messages):
        role = msg.get("role", "?")
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls", [])

        if tool_calls:
            tools_info = ", ".join(
                f"{tc['function']['name']}({tc['function']['arguments']})"
                for tc in tool_calls
            )
            lines.append(f"[{i}] {role}: tool_calls=[{tools_info}]")
        elif role == "tool":
            lines.append(f"[{i}] tool_result: {content[:300]}")
        elif content:
            lines.append(f"[{i}] {role}: {content[:500]}")
    return "\n".join(lines)


# ── Batch eval ──────────────────────────────────────────────────


def batch_judge(
    trajectories: list[tuple[str, list[dict]]],
    model_name: str | None = None,
) -> list[dict]:
    """批量评测多条轨迹。

    Args:
        trajectories: [(label, messages), ...] 列表
        model_name: 评测模型

    Returns:
        [{"label": "task-1", "score": 0.9, "reasoning": "..."}, ...]
    """
    results = []
    for label, msgs in trajectories:
        print(f"  Judging: {label}...", end=" ", flush=True)
        r = trajectory_judge(msgs, model_name)
        r["label"] = label
        results.append(r)
        symbol = "✅" if r["score"] >= 0.5 else "❌" if r["score"] >= 0 else "💥"
        print(f"{symbol} score={r['score']:.1%}")
    return results


# ── Demo ────────────────────────────────────────────────────────

if __name__ == "__main__":
    from app.agent import create_react_agent

    agent = create_react_agent()

    # 好的轨迹：直接调用 calculator
    print("跑 Agent...")
    r1 = agent.invoke(
        {"messages": [{"role": "user", "content": "计算 127*43+891/3"}]},
        config={"recursion_limit": 10},
    )
    r2 = agent.invoke(
        {"messages": [{"role": "user", "content": "今天天气怎么样？顺便算一下 127*43+891/3"}]},
        config={"recursion_limit": 10},
    )

    # 提取 messages
    def to_messages(result):
        msgs = []
        for m in result.get("messages", []):
            entry = {}
            t = getattr(m, "type", "?")
            entry["role"] = {"human": "user", "ai": "assistant", "tool": "tool"}.get(t, t)
            if getattr(m, "content", ""):
                entry["content"] = m.content
            tc = getattr(m, "tool_calls", None)
            if tc:
                entry["tool_calls"] = [
                    {"function": {"name": t["name"], "arguments": json.dumps(t["args"], ensure_ascii=False)}}
                    for t in tc
                ]
            msgs.append(entry)
        return msgs

    good = to_messages(r1)
    bad = to_messages(r2)

    print("\n评测:")
    results = batch_judge([
        ("直接计算", good),
        ("先聊天气再计算", bad),
    ])

    print(f"\n结果:")
    for r in results:
        print(f"  {r['label']}: score={r['score']:.1%}")
        print(f"    {r['reasoning'][:150]}")
