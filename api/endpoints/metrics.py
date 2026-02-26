"""GET /metrics — Prometheus text-format metrics."""

from __future__ import annotations

import time

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from platform.registry import get_startup_time

router = APIRouter()

# ── Custom registry so default Python collectors don't pollute output ──
REGISTRY = CollectorRegistry()

llm_calls_total = Counter(
    "llm_calls_total",
    "Total number of LLM calls",
    labelnames=["model_id", "status"],
    registry=REGISTRY,
)

llm_tokens_total = Counter(
    "llm_tokens_total",
    "Total tokens consumed",
    labelnames=["model_id", "type"],
    registry=REGISTRY,
)

llm_latency_seconds = Histogram(
    "llm_latency_seconds",
    "LLM call latency in seconds",
    registry=REGISTRY,
)

tool_calls_total = Counter(
    "tool_calls_total",
    "Total number of tool calls",
    labelnames=["tool_name", "status"],
    registry=REGISTRY,
)

active_threads_gauge = Gauge(
    "active_threads",
    "Number of active conversation threads",
    registry=REGISTRY,
)

agent_uptime_seconds_gauge = Gauge(
    "agent_uptime_seconds",
    "Agent uptime in seconds",
    registry=REGISTRY,
)


def record_llm_call(model_id: str, status: str, latency: float, input_tokens: int, output_tokens: int) -> None:
    """Helper called from /invoke to update LLM metrics."""
    llm_calls_total.labels(model_id=model_id, status=status).inc()
    llm_tokens_total.labels(model_id=model_id, type="input").inc(input_tokens)
    llm_tokens_total.labels(model_id=model_id, type="output").inc(output_tokens)
    llm_latency_seconds.observe(latency)


def record_tool_call(tool_name: str, status: str) -> None:
    """Helper called from nodes to update tool metrics."""
    tool_calls_total.labels(tool_name=tool_name, status=status).inc()


@router.get("/metrics")
async def metrics() -> PlainTextResponse:
    # Refresh dynamic gauges.
    try:
        from agent.graph import get_active_threads
        active_threads_gauge.set(len(get_active_threads()))
    except Exception:
        pass
    agent_uptime_seconds_gauge.set(round(time.monotonic() - get_startup_time(), 1))

    return PlainTextResponse(
        content=generate_latest(REGISTRY).decode("utf-8"),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )