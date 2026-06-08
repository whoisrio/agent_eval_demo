"""
DeepAgent Tracing — SDK / OTLP 双模式

通过 .env 中的 TRACE_MODE 切换:
  TRACE_MODE=otlp  (默认) → OpenTelemetry 自动 instrument + OTLP exporter
  TRACE_MODE=sdk           → LangFuse SDK CallbackHandler

两种模式都零侵入——Agent 创建时自动初始化，invoke 自动上报。
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# OTLP 模式：必须在任何 LangChain 导入前完成完整 OTel 初始化 + instrument
# deepagents 内部引用了大量 langchain 模块，所以必须在 import deepagents 之前设置好
if os.getenv("TRACE_MODE", "otlp") != "sdk":
    _pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip('"')
    _sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip('"')
    if _pk and _sk:
        import base64
        host = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
        otlp_endpoint = f"{host}/api/public/otel/v1/traces"
        auth = base64.b64encode(f"{_pk}:{_sk}".encode()).decode()

        from opentelemetry import trace
        from opentelemetry.sdk.resources import SERVICE_NAME, Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        service = os.getenv("OTEL_SERVICE_NAME", "bfcl-evals")
        provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service}))
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(
                endpoint=otlp_endpoint,
                headers={"Authorization": f"Basic {auth}"},
            ))
        )
        trace.set_tracer_provider(provider)

        try:
            from opentelemetry.instrumentation.langchain import LangchainInstrumentor
            LangchainInstrumentor().instrument()
        except ImportError:
            pass

_initialized = False
_trace_mode: str = ""


def _read_config():
    global _trace_mode
    if not _trace_mode:
        _trace_mode = os.getenv("TRACE_MODE", "otlp").lower()


# ── OTLP Mode ──────────────────────────────────────────────────


def _init_otlp() -> object | None:
    """OTLP 已在模块级初始化，这里只打印确认信息。"""
    host = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
    service = os.getenv("OTEL_SERVICE_NAME", "bfcl-evals")
    print(f"🔭 OTel tracing: {host}/api/public/otel/v1/traces (service={service})")
    return None


# ── SDK Mode ───────────────────────────────────────────────────


def _init_sdk() -> object | None:
    """初始化 LangFuse SDK → 返回 CallbackHandler。"""
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip('"')
    if not pk:
        return None

    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    Langfuse()  # 全局 client
    handler = CallbackHandler(public_key=pk)
    print(f"🔭 LangFuse SDK tracing: active")
    return handler


# ── Public API ─────────────────────────────────────────────────


def init_tracing() -> object | None:
    """初始化 tracing，返回 CallbackHandler（OTLP 模式返回 None）。

    幂等调用，后续调用直接返回缓存结果。
    """
    global _initialized, _trace_mode
    if _initialized:
        return _get_cached_handler()

    _read_config()

    if _trace_mode == "sdk":
        handler = _init_sdk()
    else:
        handler = _init_otlp()

    _initialized = True
    return handler


_cached_handler: object | None = None


def _get_cached_handler() -> object | None:
    return _cached_handler


def get_callback() -> object | None:
    """获取 CallbackHandler。SDK 模式返回 handler，OTLP 模式返回 None。

    OTLP 模式通过全局 TracerProvider 自动捕获。
    注意：LangchainInstrumentor 需要一个活跃的 root span 才能正常工作。
    调用方应在 agent.invoke 前创建 root span。
    """
    global _cached_handler
    if not _initialized:
        handler = init_tracing()
        _cached_handler = handler
        return handler
    return _cached_handler


def start_trace(name: str = "agent-invoke", input_data: dict | None = None):
    """OTLP 模式：创建 root span，使 LangchainInstrumentor 的子 span 有父 trace。

    用法：
        span_ctx = start_trace("my-task", {"messages": [...]})
        result = agent.invoke(...)
        span_ctx.set_output(result)

    SDK 模式下返回空 context。
    """
    import json
    _read_config()
    if _trace_mode != "otlp":
        import contextlib
        return _OtelSpanCtx(None, None)

    from opentelemetry import trace as otel_trace
    tracer = otel_trace.get_tracer("bfcl-evals")
    span = tracer.start_span(name)

    if input_data:
        span.set_attribute("langfuse.trace.input", json.dumps(input_data, ensure_ascii=False, default=str))

    return _OtelSpanCtx(tracer, span, input_data)


class _OtelSpanCtx:
    """包装 OTel span，支持 context manager 和手动 set_output。"""

    def __init__(self, tracer, span, input_data=None):
        self._span = span
        self._input = input_data
        self._token = None

    def __enter__(self):
        if self._span:
            from opentelemetry import trace as otel_trace
            self._token = otel_trace.use_span(self._span, end_on_exit=True)
            self._token.__enter__()
        return self

    def __exit__(self, *args):
        if self._token:
            self._token.__exit__(*args)

    def set_output(self, output: dict):
        import json
        if self._span:
            self._span.set_attribute(
                "langfuse.trace.output",
                json.dumps(_serialize_messages(output.get("messages", [])), ensure_ascii=False),
            )


def _serialize_messages(messages: list) -> list[dict]:
    """将 LangChain message objects 序列化为 dict 列表。"""
    result = []
    for m in messages:
        entry = {"role": getattr(m, "type", getattr(m, "role", "?"))}
        content = getattr(m, "content", "")
        if content:
            entry["content"] = str(content)[:500]
        tc = getattr(m, "tool_calls", None)
        if tc:
            entry["tool_calls"] = [
                {"name": t.get("name", "?"), "args": str(t.get("args", {}))[:200]}
                for t in tc
            ]
        result.append(entry)
    return result


def flush():
    """Flush 待发送的数据。"""
    if _trace_mode == "sdk":
        from langfuse import Langfuse
        Langfuse().flush()
    else:
        from opentelemetry import trace
        p = trace.get_tracer_provider()
        if hasattr(p, "force_flush"):
            p.force_flush()


def shutdown():
    """关闭 tracing。"""
    flush()
    if _trace_mode != "sdk":
        from opentelemetry import trace
        p = trace.get_tracer_provider()
        if hasattr(p, "shutdown"):
            p.shutdown()
