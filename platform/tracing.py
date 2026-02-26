"""OpenTelemetry tracing and LangGraph callback handler.

WHY THIS EXISTS
---------------
Observability is a mandatory platform contract.  Every LLM call, tool
invocation, and chain step must produce a trace span so the platform
can enforce cost controls, audit model usage, and surface latency
regressions.  This module wires up OpenTelemetry with an OTLP/HTTP
exporter pointed at Langfuse (which speaks OTLP) and exposes a
``TracingMiddleware`` callback handler that LangGraph invokes at each
lifecycle event.

An in-memory circular buffer of the last 100 completed traces is kept
so the ``/traces`` API endpoint can return recent traces without
querying Langfuse.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

import structlog
from langchain_core.callbacks import BaseCallbackHandler
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from platform.config import Settings

logger = structlog.get_logger(__name__)

# Circular buffer for the /traces endpoint.
_trace_buffer: deque[dict] = deque(maxlen=100)


def get_trace_buffer() -> deque[dict]:
    return _trace_buffer


def setup_otel(settings: Settings) -> trace.Tracer:
    """Initialise the OpenTelemetry SDK and return a Tracer.

    The OTLP/HTTP exporter is pointed at the Langfuse host so traces
    appear in the Langfuse UI.  If the exporter cannot connect at
    startup the SDK silently buffers spans and retries — no crash.
    """
    resource = Resource.create(
        {
            "service.name": settings.agent_name,
            "service.version": settings.agent_version,
            "deployment.environment": settings.environment,
        }
    )

    provider = TracerProvider(resource=resource)

    try:
        exporter = OTLPSpanExporter(
            endpoint=f"{settings.langfuse_host}/api/public/otel/v1/traces",
            headers={
                "x-langfuse-public-key": settings.langfuse_public_key,
                "x-langfuse-secret-key": settings.langfuse_secret_key,
            },
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))
    except Exception as exc:
        logger.warning(
            "tracing.otel_exporter_init_failed",
            error=str(exc),
            agent_name=settings.agent_name,
            environment=settings.environment,
        )

    trace.set_tracer_provider(provider)
    return trace.get_tracer(settings.agent_name)


class TracingMiddleware(BaseCallbackHandler):
    """LangGraph callback handler that emits OpenTelemetry spans.

    WHY: The platform requires every agent to produce structured traces
    so operational dashboards, cost attribution, and debugging tools work
    uniformly across all agents.

    Each callback method creates or finishes a span and attaches the
    mandatory platform attributes (agent.name, agent.version, tenant.team,
    environment, thread_id).
    """

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._tracer = setup_otel(settings)
        # Map run_id → (span, start_time) so we can close spans on _end callbacks.
        self._active_spans: dict[str, tuple[Any, float]] = {}
        # Accumulator for the current top-level trace.
        self._current_trace: Optional[dict] = None

    # -- helpers ----------------------------------------------------------

    def _base_attributes(self, thread_id: str = "") -> dict[str, str]:
        return {
            "agent.name": self._settings.agent_name,
            "agent.version": self._settings.agent_version,
            "tenant.team": "",
            "environment": self._settings.environment,
            "thread_id": thread_id,
        }

    def _start_span(self, name: str, run_id: str, metadata: dict | None = None) -> None:
        thread_id = (metadata or {}).get("thread_id", "")
        span = self._tracer.start_span(name, attributes=self._base_attributes(thread_id))
        self._active_spans[run_id] = (span, time.monotonic())

    def _end_span(self, run_id: str, error: str | None = None) -> None:
        entry = self._active_spans.pop(run_id, None)
        if entry is None:
            return
        span, start = entry
        if error:
            span.set_attribute("error", True)
            span.set_attribute("error.message", error)
        span.end()

    def _record_trace(self, kind: str, run_id: str, extra: dict | None = None) -> None:
        record = {
            "trace_id": run_id,
            "kind": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_name": self._settings.agent_name,
            "environment": self._settings.environment,
            **(extra or {}),
        }
        _trace_buffer.append(record)

    # -- chain callbacks --------------------------------------------------

    def on_chain_start(self, serialized: dict, inputs: dict, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        metadata = kwargs.get("metadata", {})
        self._start_span("chain", str(run_id), metadata)

    def on_chain_end(self, outputs: dict, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._end_span(str(run_id))
        self._record_trace("chain", str(run_id))

    def on_chain_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._end_span(str(run_id), error=str(error))

    # -- LLM callbacks ----------------------------------------------------

    def on_llm_start(self, serialized: dict, prompts: list[str], *, run_id: uuid.UUID, **kwargs: Any) -> None:
        metadata = kwargs.get("metadata", {})
        self._start_span("llm", str(run_id), metadata)

    def on_llm_end(self, response: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._end_span(str(run_id))
        usage: dict = {}
        if hasattr(response, "llm_output") and response.llm_output:
            token_usage = response.llm_output.get("token_usage") or response.llm_output.get("usage", {})
            usage = {
                "input_tokens": token_usage.get("prompt_tokens", 0),
                "output_tokens": token_usage.get("completion_tokens", 0),
            }
        self._record_trace("llm", str(run_id), extra={"usage": usage})

    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._end_span(str(run_id), error=str(error))

    # -- Tool callbacks ---------------------------------------------------

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        metadata = kwargs.get("metadata", {})
        self._start_span("tool", str(run_id), metadata)

    def on_tool_end(self, output: str, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._end_span(str(run_id))
        self._record_trace("tool", str(run_id))

    def on_tool_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._end_span(str(run_id), error=str(error))

    # -- Agent callbacks --------------------------------------------------

    def on_agent_action(self, action: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        metadata = kwargs.get("metadata", {})
        self._start_span("agent_action", str(run_id), metadata)

    def on_agent_finish(self, finish: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._end_span(str(run_id))
        self._record_trace("agent_finish", str(run_id))

    # -- flush ------------------------------------------------------------

    def flush(self) -> None:
        """Force-flush any buffered spans to the exporter."""
        provider = trace.get_tracer_provider()
        if hasattr(provider, "force_flush"):
            try:
                provider.force_flush(timeout_millis=5000)
            except Exception as exc:
                logger.warning("tracing.flush_failed", error=str(exc))