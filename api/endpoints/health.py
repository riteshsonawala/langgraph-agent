"""GET /health — lightweight liveness probe."""

from __future__ import annotations

import time

from fastapi import APIRouter

from platform.config import get_settings
from platform.registry import get_startup_time

router = APIRouter()


@router.get("/health")
async def health() -> dict:
    settings = get_settings()
    uptime = round(time.monotonic() - get_startup_time(), 1)
    return {
        "status": "healthy",
        "uptime_seconds": uptime,
        "version": settings.agent_version,
        "agent_name": settings.agent_name,
    }