"""POST /shutdown — initiate graceful shutdown."""

from __future__ import annotations

import asyncio
import os
import signal

import structlog
from fastapi import APIRouter, Request

from platform.config import get_settings
from platform.registry import deregister
from platform.tracing import TracingMiddleware

router = APIRouter()
logger = structlog.get_logger(__name__)


@router.post("/shutdown")
async def shutdown(request: Request) -> dict:
    settings = get_settings()

    logger.info(
        "shutdown.initiated",
        agent_name=settings.agent_name,
        environment=settings.environment,
    )

    # 1. Stop accepting new /invoke requests.
    request.app.state.shutting_down = True

    # 2. Wait up to 30 seconds for in-flight requests to complete.
    #    We poll the active-threads count as a proxy.
    for _ in range(60):
        try:
            from agent.graph import get_active_threads
            if len(get_active_threads()) == 0:
                break
        except Exception:
            break
        await asyncio.sleep(0.5)

    # 3. Flush traces.
    graph = getattr(request.app.state, "graph", None)
    if graph is not None:
        tracing: TracingMiddleware = graph._platform_tracing
        tracing.flush()

    # 4. Deregister from the registry.
    await deregister(settings)

    logger.info(
        "shutdown.complete",
        agent_name=settings.agent_name,
        environment=settings.environment,
    )

    # 5. Schedule process exit so this response can be sent first.
    asyncio.get_event_loop().call_later(1.0, lambda: os.kill(os.getpid(), signal.SIGTERM))

    return {"status": "shutting_down"}