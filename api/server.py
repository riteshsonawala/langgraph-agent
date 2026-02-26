"""FastAPI application with platform lifecycle management.

The ``lifespan`` context manager orchestrates startup and shutdown in the
exact order required by platform contracts:

Startup:
  1. Load and validate configuration (env → .env → AWS Parameter Store).
  2. Resolve any ``sm://`` secret references via AWS Secrets Manager.
  3. Register with the platform agent registry.
  4. Start the 30-second heartbeat background task.
  5. Compile the LangGraph graph.
  6. Mount all endpoint routers.

Shutdown:
  1. Flush buffered OpenTelemetry spans.
  2. Deregister from the platform registry (cancels heartbeat).
"""

from __future__ import annotations

import signal
import asyncio
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent.graph import build_graph
from api.endpoints import (
    capabilities,
    config,
    details,
    health,
    invoke,
    metrics,
    ready,
    shutdown,
    threads,
    traces,
)
from platform.config import get_settings
from platform.middleware import RequestIDMiddleware
from platform.registry import deregister, register, start_heartbeat
from platform.secrets import resolve_secrets

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the full agent lifecycle."""
    settings = get_settings()

    # Configure structlog.
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(structlog, settings.log_level.upper(), structlog.INFO) if hasattr(structlog, settings.log_level.upper()) else 20
        ),
    )

    logger.info(
        "startup.begin",
        agent_name=settings.agent_name,
        agent_version=settings.agent_version,
        environment=settings.environment,
    )

    # 1. Resolve secrets.
    resolve_secrets(settings)

    # 2. Register with platform registry.
    await register(settings)

    # 3. Start heartbeat.
    start_heartbeat(settings)

    # 4. Build graph.
    compiled_graph = build_graph(settings)
    app.state.graph = compiled_graph
    app.state.shutting_down = False

    logger.info(
        "startup.complete",
        agent_name=settings.agent_name,
        environment=settings.environment,
    )

    # ── handle SIGTERM / SIGINT gracefully ──
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(_signal_shutdown(s, settings, compiled_graph)))

    yield

    # ── Shutdown ──
    logger.info("shutdown.begin", agent_name=settings.agent_name, environment=settings.environment)

    # Flush traces.
    compiled_graph._platform_tracing.flush()

    # Deregister.
    await deregister(settings)

    logger.info("shutdown.complete", agent_name=settings.agent_name, environment=settings.environment)


async def _signal_shutdown(sig: signal.Signals, settings, compiled_graph) -> None:
    """Handle OS signals by flushing and deregistering."""
    logger.info("signal.received", signal=sig.name, agent_name=settings.agent_name)
    compiled_graph._platform_tracing.flush()
    await deregister(settings)


# ── App construction ─────────────────────────────────────────────────

app = FastAPI(
    title="LangGraph Agent",
    version="0.1.0",
    lifespan=lifespan,
)

# Middleware (executed bottom-to-top: RequestID runs first).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIDMiddleware)

# Routers.
app.include_router(health.router)
app.include_router(ready.router)
app.include_router(metrics.router)
app.include_router(details.router)
app.include_router(capabilities.router)
app.include_router(config.router)
app.include_router(threads.router)
app.include_router(traces.router)
app.include_router(invoke.router)
app.include_router(shutdown.router)