"""POST /invoke — run a user message through the LangGraph agent."""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional

import structlog
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from agent.graph import invoke_graph
from api.endpoints.metrics import record_llm_call

router = APIRouter()
logger = structlog.get_logger(__name__)


class InvokeRequest(BaseModel):
    input: str = Field(description="User message text")
    thread_id: Optional[str] = Field(default=None, description="Conversation thread ID (generated if omitted)")
    metadata: Optional[dict[str, Any]] = Field(default=None, description="Arbitrary key-value metadata")


class UsageResponse(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class InvokeResponse(BaseModel):
    output: str
    thread_id: str
    trace_id: str
    usage: UsageResponse


@router.post("/invoke", response_model=InvokeResponse)
async def invoke(body: InvokeRequest, request: Request) -> InvokeResponse:
    # Check whether the server is shutting down.
    if getattr(request.app.state, "shutting_down", False):
        raise HTTPException(status_code=503, detail="Agent is shutting down; not accepting new requests.")

    compiled_graph = request.app.state.graph
    thread_id = body.thread_id or str(uuid.uuid4())

    logger.info(
        "invoke.start",
        thread_id=thread_id,
        input_length=len(body.input),
        agent_name=compiled_graph._platform_settings.agent_name,
        environment=compiled_graph._platform_settings.environment,
    )

    start = time.monotonic()
    try:
        result = invoke_graph(
            compiled_graph,
            input_text=body.input,
            thread_id=thread_id,
            metadata=body.metadata,
        )
    except Exception as exc:
        logger.error(
            "invoke.error",
            thread_id=thread_id,
            error=str(exc),
        )
        raise HTTPException(status_code=500, detail=str(exc))
    elapsed = time.monotonic() - start

    # Record metrics.
    model_id = "us.anthropic.claude-sonnet-4-20250514"
    record_llm_call(
        model_id=model_id,
        status="success",
        latency=elapsed,
        input_tokens=result["usage"]["input_tokens"],
        output_tokens=result["usage"]["output_tokens"],
    )

    return InvokeResponse(
        output=result["output"],
        thread_id=result["thread_id"],
        trace_id=result["trace_id"],
        usage=UsageResponse(**result["usage"]),
    )