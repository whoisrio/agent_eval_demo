"""
agentevals Demo v2 — Graph Trajectory 评测

核心能力:
  extract_langgraph_trajectory_from_thread — 从 LangGraph thread 自动提取轨迹
  create_graph_trajectory_strict_match — 节点序列精确匹配
  create_graph_trajectory_llm_as_judge — LLM 评委节点访问顺序

deepagents 底层就是 LangGraph，所以直接兼容。
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def demo_graph_trajectory():
    print("=" * 60)
    print("Graph Trajectory — 自动提取 + 评测")
    print("=" * 60)

    import os as _os
    from deepagents import create_deep_agent
    from langgraph.checkpoint.memory import MemorySaver
    from langchain_openai import ChatOpenAI
    from app.agent.tools import web_search, web_fetch
    from app.agent.general_agent.agent import SYSTEM_PROMPT, calculator

    model_name = _os.getenv("EVAL_MODEL", "qwen3.6-35b-a3b")
    if ":" not in model_name:
        model_name = f"openai:{model_name}"

    llm = ChatOpenAI(
        model=model_name.partition(":")[2],
        openai_api_key=_os.getenv("OPENAI_API_KEY"),
        openai_api_base=_os.getenv("OPENAI_BASE_URL"),
        temperature=0,
    )

    agent = create_deep_agent(
        model=llm,
        tools=[web_search, web_fetch, calculator],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=MemorySaver(),
    )

    # ── 跑一次，用 thread_id 标记 ──
    print("\n运行 Agent...")
    agent.invoke(
        {"messages": [{"role": "user", "content": "计算 (15+37)*(89-42)/2 的结果"}]},
        config={"configurable": {"thread_id": "test-calc"}},
    )

    # ── 自动提取轨迹 —— 不用手动拼消息，一条函数搞定 ──
    from agentevals.graph_trajectory.utils import (
        extract_langgraph_trajectory_from_thread,
    )

    trajectory = extract_langgraph_trajectory_from_thread(
        agent, {"configurable": {"thread_id": "test-calc"}}
    )

    print(f"\n自动提取的轨迹:")
    steps = trajectory.get("steps", [[]])[0] if trajectory.get("steps") else []
    print(f"  节点序列 ({len(steps)} 步):")
    for i, s in enumerate(steps):
        print(f"    [{i}] {s}")

    print(
        "\n解读:"
        "\n  extract_langgraph_trajectory_from_thread → 一键从 thread 提取全链路"
        "\n  不需要手动拼 OpenAI 格式 messages，一条函数拿到完整 steps"
        "\n  这就是 agentevals 对你唯一有用的能力"
    )


if __name__ == "__main__":
    demo_graph_trajectory()
