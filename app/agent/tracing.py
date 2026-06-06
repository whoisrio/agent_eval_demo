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

_initialized = False
_trace_mode: str = ""


def _read_config():
    global _trace_mode
    if not _trace_mode:
        _trace_mode = os.getenv("TRACE_MODE", "otlp").lower()


# ── OTLP Mode ──────────────────────────────────────────────────


def _init_otlp() -> object | None:
    """初始化 OTel → LangChain auto-instrumentation → OTLP exporter。"""
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    if not endpoint:
        return None

    # 1. 初始化 OTel SDK
    from opentelemetry import trace
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    service = os.getenv("OTEL_SERVICE_NAME", "bfcl-evals")
    resource = Resource.create({SERVICE_NAME: service})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces"))
    )
    trace.set_tracer_provider(provider)

    # 2. 自动 instrument LangChain（捕获 LLM 调用 + 工具执行）
    try:
        from opentelemetry.instrumentation.langchain import LangchainInstrumentor

        LangchainInstrumentor().instrument()
    except ImportError:
        pass

    print(f"🔭 OTel tracing: {endpoint} (service={service})")
    return None  # OTLP 不需要 callback handler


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
    
    OTLP 模式通过全局 TracerProvider 自动捕获，不需要 callback。
    """
    global _cached_handler
    if not _initialized:
        handler = init_tracing()
        _cached_handler = handler
        return handler
    return _cached_handler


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
