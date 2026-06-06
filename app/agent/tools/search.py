"""
Web Search Tool — 免费联网搜索

基于 DuckDuckGo，无需 API Key，无配额限制。
使用时注意频率，避免被限流。
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """联网搜索最新信息。用于查新闻、事实、文档、技术方案等。

    Args:
        query: 搜索关键词
        max_results: 返回结果数量，默认 5
    """
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        if not results:
            return f"未找到关于 '{query}' 的相关结果"

        lines = [f"搜索 '{query}' 的结果 ({len(results)} 条):\n"]
        for i, r in enumerate(results):
            title = r.get("title", "")
            body = r.get("body", "")
            href = r.get("href", "")
            lines.append(f"[{i+1}] {title}\n    {body}\n    {href}\n")
        return "\n".join(lines)

    except ImportError:
        return "搜索功能不可用: 请安装 duckduckgo-search (uv add duckduckgo-search)"
    except Exception as e:
        return f"搜索出错: {e}"
