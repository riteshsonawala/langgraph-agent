"""LangGraph ReAct agent graph.

Builds a two-node graph:

    call_model ──► should_continue? ──► call_tools ──► call_model  (loop)
                         │
                         └──► END

``call_model`` invokes the LLM.  If the LLM response contains tool calls
the conditional edge routes to ``call_tools``; otherwise the graph ends.

Thread persistence is provided by ``MemorySaver`` so conversations survive
across multiple ``/invoke`` requests sharing the same ``thread_id``.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from threading import Lock
from typing import Any

import structlog
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from agent.nodes import call_model, call_tools
from agent.state import AgentState
from agent.tools import TOOLS
from platform.config import Settings
from platform.tracing import TracingMiddleware

logger = structlog.get_logger(__name__)

# ── Thread tracking ─────────────────────────────────────────────────
_threads: dict[str, dict[str, Any]] = {}
_threads_lock = Lock()


def get_active_threads() -> dict[str, dict[str, Any]]:
    """Return a snapshot of tracked threads (used by /threads endpoint)."""
    with _threads_lock:
        return dict(_threads)


def _track_thread(thread_id: str, message_count: int) -> None:
    """Record or update metadata for a conversation thread."""
    now = datetime.now(timezone.utc).isoformat()
    with _threads_lock:
        if thread_id in _threads:
            _threads[thread_id]["last_active"] = now
            _threads[thread_id]["message_count"] = message_count
        else:
            _threads[thread_id] = {
                "thread_id": thread_id,
                "created_at": now,
                "last_active": now,
                "message_count": message_count,
                "status": "active",
            }


# ── Conditional routing ─────────────────────────────────────────────

def _should_continue(state: AgentState) -> str:
    """Route to 'call_tools' if the last message has tool calls, else END."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "call_tools"
    return END


# ── Graph builder ────────────────────────────────────────────────────

def build_graph(settings: Settings) -> StateGraph:
    """Construct and compile the ReAct graph.

    The compiled graph is ready to be invoked with
    ``graph.invoke(state, config)``.
    """
    # Build the LLM, routing through the platform gateway.
    model = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-20250514",
        region_name=settings.aws_region,
        base_url=settings.gateway_url,
    )
    model_with_tools = model.bind_tools(TOOLS)

    # Build the graph.
    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("call_tools", call_tools)

    graph.set_entry_point("call_model")
    graph.add_conditional_edges("call_model", _should_continue)
    graph.add_edge("call_tools", "call_model")

    # Compile with memory and tracing.
    memory = MemorySaver()
    tracing = TracingMiddleware(settings)

    tools_by_name = {t.name: t for t in TOOLS}

    compiled = graph.compile(
        checkpointer=memory,
    )

    # Store references on the compiled graph for access by the server.
    compiled._platform_settings = settings  # type: ignore[attr-defined]
    compiled._platform_tracing = tracing  # type: ignore[attr-defined]
    compiled._platform_model = model_with_tools  # type: ignore[attr-defined]
    compiled._platform_tools_by_name = tools_by_name  # type: ignore[attr-defined]

    logger.info(
        "graph.compiled",
        agent_name=settings.agent_name,
        environment=settings.environment,
        tool_count=len(TOOLS),
    )

    return compiled


def invoke_graph(
    compiled_graph: Any,
    input_text: str,
    thread_id: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a single user turn through the graph and return the result.

    Returns a dict with ``output``, ``thread_id``, ``trace_id``, and
    ``usage`` suitable for the ``/invoke`` endpoint response.
    """
    from langchain_core.messages import HumanMessage
    import uuid

    settings: Settings = compiled_graph._platform_settings
    tracing: TracingMiddleware = compiled_graph._platform_tracing
    model = compiled_graph._platform_model
    tools_by_name = compiled_graph._platform_tools_by_name

    trace_id = str(uuid.uuid4())
    meta = {
        "agent_name": settings.agent_name,
        "environment": settings.environment,
        "thread_id": thread_id,
        **(metadata or {}),
    }

    config = {
        "configurable": {
            "thread_id": thread_id,
            "model": model,
            "tools_by_name": tools_by_name,
        },
        "callbacks": [tracing],
        "metadata": meta,
    }

    state_input = {
        "messages": [HumanMessage(content=input_text)],
        "thread_id": thread_id,
        "metadata": meta,
    }

    start = time.monotonic()
    result = compiled_graph.invoke(state_input, config=config)
    elapsed = time.monotonic() - start

    # Extract the final AI response.
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    output_text = ai_messages[-1].content if ai_messages else ""

    # Track the thread.
    _track_thread(thread_id, len(result["messages"]))

    # Estimate token usage from the last AI message metadata.
    usage_meta = {}
    if ai_messages and hasattr(ai_messages[-1], "usage_metadata") and ai_messages[-1].usage_metadata:
        usage_meta = ai_messages[-1].usage_metadata
    usage = {
        "input_tokens": usage_meta.get("input_tokens", 0),
        "output_tokens": usage_meta.get("output_tokens", 0),
    }

    logger.info(
        "graph.invoke.complete",
        thread_id=thread_id,
        trace_id=trace_id,
        elapsed_seconds=round(elapsed, 3),
        agent_name=settings.agent_name,
        environment=settings.environment,
    )

    return {
        "output": output_text,
        "thread_id": thread_id,
        "trace_id": trace_id,
        "usage": usage,
    }