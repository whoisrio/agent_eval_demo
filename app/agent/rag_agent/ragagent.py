"""
Agentic RAG Agent — 主动检索增强生成 Agent

基于 deepagents，主动从知识库检索 + 联网搜索补充，回答问题。

Agentic RAG 不是简单的 "检索 → 生成"，而是 Agent 自主决策:
  - 需要查哪个知识库？
  - 检索结果够不够？
  - 要不要联网补充？
  - 要不要多轮检索？

内置工具:
  - search_knowledge_base: 向量数据库语义检索
  - load_documents: 加载文档到知识库
  - tavily_search: 联网搜索（RAG 的补充数据源）
  - list_knowledge_sources: 查看已加载的文档

使用方式:
  from app.agent.rag_agent import create_rag_agent

  agent = create_rag_agent()
  await agent.load_and_index("docs/")  # 加载文档

  result = agent.invoke({"messages": [{"role": "user", "content": "..."}]})
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain_community.vectorstores import VectorStore
from langchain_core.tools import tool

load_dotenv()

# 兼容 langchain-openai: 读取 OPENAI_BASE_URL → OPENAI_API_BASE
if os.getenv("OPENAI_BASE_URL") and not os.getenv("OPENAI_API_BASE"):
    os.environ["OPENAI_API_BASE"] = os.getenv("OPENAI_BASE_URL")

# ── Agent System Prompt ────────────────────────────────────────

SYSTEM_PROMPT = """你是一个知识检索增强 (RAG) 智能助手，基于知识库和联网搜索回答问题。

## 工作模式

1. **检索知识库**: 使用 search_knowledge_base 从已加载的文档中搜索相关信息
2. **评估检索质量**: 判断检索结果是否足够回答问题
   - 足够 → 基于检索结果给出答案，注明信息来源
   - 不够 → 使用 tavily_search 联网补充
3. **多轮检索**: 如果第一轮检索结果不够，尝试换关键词重新搜索
4. **给出答案**: 整合所有来源，给出准确、有依据的回答

## 可用工具

- `search_knowledge_base`: 从本地知识库中语义搜索相关内容
- `tavily_search`: 联网搜索最新信息（补充知识库可能缺失的数据）
- `load_documents`: 导入新文档到知识库（可以加载本地文件或 URL）
- `list_knowledge_sources`: 查看知识库中已有的文档来源

## 规则

- 优先使用本地知识库，检索结果不足时才联网
- 回答中标注信息来源（来自知识库还是网络搜索）
- 如果两个来源有矛盾，指出差异并让用户自行判断
- 多轮检索时，改变关键词以获得不同角度"""


# ── Vector Store ───────────────────────────────────────────────

_VECTOR_STORE: Any = None
_EMBEDDINGS: Any = None


def _get_embeddings():
    """获取本地 Embeddings 实例（sentence-transformers，懒加载）。

    首次加载会下载模型到 ~/.cache/huggingface/，之后缓存复用。
    默认使用 BAAI/bge-small-zh-v1.5（中文小模型，512维，~100MB）。
    """
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        model_name = os.getenv(
            "EMBEDDING_MODEL",
            "BAAI/bge-small-zh-v1.5",
        )
        _EMBEDDINGS = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMBEDDINGS


def _get_project_root():
    """查找项目根目录（包含 pyproject.toml 的目录）"""
    current = os.path.dirname(os.path.abspath(__file__))
    for _ in range(10):
        if os.path.exists(os.path.join(current, "pyproject.toml")):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    # fallback: 使用 ASSETS_DIR 环境变量或当前目录
    return os.getenv("ASSETS_DIR", os.path.dirname(os.path.abspath(__file__)))


def _get_vector_store() -> VectorStore:
    """获取 Chroma 向量存储实例（懒加载+持久化）。

    数据持久化到 assets/db/chroma/ 目录。
    首次调用会初始化向量数据库。
    """
    global _VECTOR_STORE
    if _VECTOR_STORE is None:
        from langchain_chroma import Chroma

        project_root = _get_project_root()
        persist_dir = os.path.join(project_root, "assets", "db", "chroma")
        os.makedirs(persist_dir, exist_ok=True)

        embeddings = _get_embeddings()
        _VECTOR_STORE = Chroma(
            collection_name="agentic_rag",
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
    return _VECTOR_STORE


# ── RAG Tools ─────────────────────────────────────────────────


@tool
def search_knowledge_base(
    query: str,
    k: int = 4,
) -> str:
    """从本地知识库中语义检索相关内容。

    当用户的问题可能存在于已加载的文档中时使用。
    如果检索结果不够，可以改变关键词重新搜索。

    Args:
        query: 搜索查询语句
        k: 返回的结果数量，默认 4
    """
    store = _get_vector_store()
    try:
        docs = store.similarity_search_with_score(query, k=k)
        if not docs:
            return "知识库为空，请先使用 load_documents 导入文档"

        lines = [f"检索 '{query}' 的结果 ({len(docs)} 条):"]
        for i, (doc, score) in enumerate(docs):
            source = doc.metadata.get("source", "unknown")
            relevance = f"{1 - score:.0%}" if score <= 1 else f"{score:.1f}"
            lines.append(
                f"\n[{i+1}] 来源: {source} (相关度: {relevance})\n"
                f"{doc.page_content[:500]}"
                + ("..." if len(doc.page_content) > 500 else "")
            )
        return "\n".join(lines)
    except Exception as e:
        return f"知识库搜索出错: {e}"


@tool
def load_documents(
    path_or_url: str = "",
) -> str:
    """加载文档到知识库。支持本地文件路径或目录。

    支持格式: .txt, .md, .csv
    如果不传参数，默认加载 assets/res/ 目录下的所有文档。

    Args:
        path_or_url: 本地文件路径或目录路径。留空则加载默认 assets/res/ 目录。
    """
    from langchain_community.document_loaders import (
        TextLoader,
        CSVLoader,
        PyPDFLoader
    )
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    store = _get_vector_store()

    # 默认路径: assets/res/
    if not path_or_url:
        path_or_url = os.path.join(_get_project_root(), "assets", "res")

    try:
        if os.path.isdir(path_or_url):
            docs = []
            for root, _, files in os.walk(path_or_url):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    if fname.endswith((".txt", ".md", ".csv", ".pdf")):
                        try:
                            if fname.endswith(".csv"):
                                loader = CSVLoader(fpath)
                            elif fname.endswith(".pdf"):
                                loader = PyPDFLoader(fpath)
                            else:
                                # .txt, .md 都用 TextLoader
                                loader = TextLoader(fpath, encoding="utf-8")
                            docs.extend(loader.load())
                        except UnicodeDecodeError:
                            try:
                                loader = TextLoader(fpath, encoding="gbk")
                                docs.extend(loader.load())
                            except Exception:
                                pass
            if not docs:
                return f"在 {path_or_url} 中未找到 .txt/.md/.csv 文件"
        elif os.path.isfile(path_or_url):
            if path_or_url.endswith(".csv"):
                loader = CSVLoader(path_or_url)
            elif path_or_url.endswith(".csv"):
                                loader = PyPDFLoader(path_or_url)
            else:
                loader = TextLoader(path_or_url, encoding="utf-8")

            docs = loader.load()
        else:
            return f"路径不存在: {path_or_url}"

        if not docs:
            return f"未在 {path_or_url} 中找到可加载的文档"

        # 增强元数据：文件类型、大小、修改时间、加载时间
        now = datetime.now().isoformat()
        for doc in docs:
            src = doc.metadata.get("source", "")
            if src and os.path.exists(src):
                stat = os.stat(src)
                doc.metadata.update({
                    "file_type": os.path.splitext(src)[1].lstrip("."),
                    "file_size": stat.st_size,
                    "last_modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                })
            doc.metadata["loaded_at"] = now

        # 分块
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(docs)

        # 为每个块添加序号
        doc_chunk_index: dict[str, int] = {}
        for chunk in chunks:
            src = chunk.metadata.get("source", "unknown")
            idx = doc_chunk_index.get(src, 0)
            chunk.metadata["chunk_index"] = idx
            doc_chunk_index[src] = idx + 1

        # 回填 total_chunks
        for chunk in chunks:
            src = chunk.metadata.get("source", "")
            chunk.metadata["total_chunks"] = doc_chunk_index.get(src, 0)

        # 写入向量库
        store.add_documents(chunks)

        return (
            f"已加载 {len(docs)} 个文档 → {len(chunks)} 个块到知识库\n"
            f"路径: {path_or_url}\n"
            + "\n".join(f"  - {d.metadata.get('source', 'unknown')}" for d in docs[:10])
            + ("\n  ..." if len(docs) > 10 else "")
        )
    except Exception as e:
        return f"加载文档出错: {e}"


@tool
def list_knowledge_sources() -> str:
    """列出知识库中已有的文档来源，含元数据"""
    store = _get_vector_store()
    try:
        result = store.get()
        if not result or not result.get("ids"):
            return "知识库为空，请先使用 load_documents 导入文档"

        # 按 source 聚合统计
        sources: dict[str, dict] = {}
        for i, meta in enumerate(result.get("metadatas", []) or []):
            if not meta:
                continue
            src = meta.get("source", "unknown")
            if src not in sources:
                sources[src] = {
                    "file_type": meta.get("file_type", "?"),
                    "file_size": meta.get("file_size", 0),
                    "last_modified": meta.get("last_modified", ""),
                    "loaded_at": meta.get("loaded_at", ""),
                    "chunks": 0,
                }
            sources[src]["chunks"] += 1

        lines = [f"知识库状态: 共 {len(result['ids'])} 个文本块, {len(sources)} 个来源"]
        for src, info in sorted(sources.items()):
            fname = os.path.basename(src)
            size_kb = info["file_size"] / 1024 if info["file_size"] else 0
            lines.append(
                f"  [{info['file_type']}] {fname}"
                f"  ({size_kb:.1f}KB, {info['chunks']} 块)"
                f"  修改: {info['last_modified'][:10] if info['last_modified'] else '?'}"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"查询知识库状态出错: {e}"


@tool
def tavily_search(query: str) -> str:
    """联网搜索最新信息。当知识库检索结果不足时使用。

    Args:
        query: 搜索关键词
    """
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY", ""))
        result = client.search(query, max_results=5)
        if not result.get("results"):
            return f"搜索 '{query}' 未找到相关结果"

        lines = []
        for r in result["results"]:
            lines.append(
                f"- {r.get('title', '')}\n"
                f"  {r.get('content', '')[:200]}...\n"
                f"  {r.get('url', '')}"
            )
        return "\n\n".join(lines)
    except ImportError:
        return "Tavily 搜索不可用，请确保 tavily-python 已安装"
    except Exception as e:
        return f"搜索出错: {e}"


# ── Agent Factory ──────────────────────────────────────────────


def create_rag_agent(
    model: str | None = None,
    additional_tools: list[Any] | None = None,
    system_prompt: str | None = None,
) -> Any:
    """创建 Agentic RAG Agent 实例。

    Args:
        model: 模型标识符，如 'openai:gpt-4o-mini'，默认从 EVAL_MODEL 读取
        additional_tools: 额外的自定义工具
        system_prompt: 自定义提示词，默认使用内置 RAG prompt

    Returns:
        deepagents CompiledStateGraph
    """
    import os as _os

    resolved_model = model or _os.getenv("EVAL_MODEL", "openai:gpt-4o-mini")
    # 自动补全 provider 前缀
    if ":" not in resolved_model and _os.getenv("OPENAI_BASE_URL"):
        resolved_model = f"openai:{resolved_model}"

    tools = [
        search_knowledge_base,
        load_documents,
        list_knowledge_sources,
        tavily_search,
    ]
    if additional_tools:
        tools.extend(additional_tools)

    # deepagents 的 openai: 前缀默认使用 Responses API
    # 而 OpenAI 兼容服务通常只支持 Chat Completions API
    if resolved_model.startswith("openai:") and _os.getenv("OPENAI_BASE_URL"):
        from langchain_openai import ChatOpenAI

        model_instance = ChatOpenAI(
            model=resolved_model.partition(":")[2],
            openai_api_key=_os.getenv("OPENAI_API_KEY"),
            openai_api_base=_os.getenv("OPENAI_API_BASE") or _os.getenv("OPENAI_BASE_URL"),
            temperature=0,
        )
        model_arg: str | Any = model_instance
    else:
        model_arg = resolved_model

    return create_deep_agent(
        model=model_arg,
        tools=tools,
        system_prompt=system_prompt or SYSTEM_PROMPT,
    )


# ── Quick Test ─────────────────────────────────────────────────

if __name__ == "__main__":
    print("Agentic RAG Agent 创建测试")
    agent = create_rag_agent()


    from pathlib import Path

    prj_root = _get_project_root()
    doc_dirs = Path(prj_root+"/assets/res")

    #for items in doc_dirs.glob("*"):
    load_documents.invoke(str(doc_dirs))
    
    # # 先加载一些示例文档
    # import tempfile

    # with tempfile.TemporaryDirectory() as tmpdir:
    #     doc_path = os.path.join(tmpdir, "sample.txt")
    #     with open(doc_path, "w") as f:
    #         f.write("Python 是一种解释型、面向对象的高级编程语言。")
    #         f.write("它由 Guido van Rossum 于 1991 年首次发布。")
    #         f.write("Python 的设计哲学强调代码的可读性和简洁的语法。\n")
    #         f.write("LangChain 是一个用于构建 LLM 应用的框架。")
    #         f.write("DeepAgents 是 LangChain 生态中的 Agent 构建工具。\n")

    #     load_documents.invoke({"path_or_url": tmpdir})

    sources = list_knowledge_sources.invoke({})
    print(f"\n知识库状态:\n{sources}")

    result = search_knowledge_base.invoke({"query": "悉达多是谁", "k": 2})
    print(f"\n检索结果:\n{result}")
