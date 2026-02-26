"""GET /traces — recent traces from the in-memory circular buffer."""

from __future__ import annotations

from fastapi import APIRouter, Query

from platform.tracing import get_trace_buffer

router = APIRouter()


@router.get("/traces")
async def traces(limit: int = Query(default=20, ge=1, le=100)) -> list[dict]:
    buffer = get_trace_buffer()
    # Return the most recent N entries (newest last).
    items = list(buffer)
    return items[-limit:]