"""Agent lifecycle registration with the platform registry.

WHY THIS EXISTS
---------------
The platform registry is the single source of truth for which agents are
running, what capabilities they expose, and whether they are healthy.
This module handles three lifecycle events:

1. **Register** — on startup, POST the agent's manifest plus runtime
   metadata so the registry knows a new instance is alive.
2. **Heartbeat** — every 30 seconds, POST a lightweight health payload so
   the registry can mark stale agents as unhealthy.
3. **Deregister** — on SIGTERM / SIGINT, POST a deregistration call so the
   registry immediately stops routing traffic to this instance.

If the registry is unreachable at any point, a structured warning is logged
and the agent continues running.  The agent must never crash due to registry
unavailability — this is a hard platform contract.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import structlog
import yaml

from platform.config import Settings

logger = structlog.get_logger(__name__)

_heartbeat_task: Optional[asyncio.Task] = None
_startup_time: float = time.monotonic()
_registered: bool = False


def _load_manifest() -> dict:
    """Read and parse the manifest.yaml shipped with the agent image."""
    manifest_path = Path(__file__).resolve().parent.parent / "manifest.yaml"
    with open(manifest_path, "r") as fh:
        return yaml.safe_load(fh)


def _runtime_info() -> dict[str, Any]:
    """Collect runtime metadata that supplements the static manifest."""
    return {
        "hostname": socket.gethostname(),
        "pod_ip": _get_pod_ip(),
        "startup_timestamp": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
    }


def _get_pod_ip() -> str:
    """Best-effort attempt to discover the pod / container IP."""
    try:
        return socket.gethostbyname(socket.gethostname())
    except socket.gaierror:
        return "127.0.0.1"


async def register(settings: Settings) -> None:
    """POST manifest + runtime info to the registry.

    A failure here is non-fatal: the agent will still serve traffic,
    but it will be invisible to the platform control plane until the
    next successful heartbeat.
    """
    global _registered, _startup_time
    _startup_time = time.monotonic()

    manifest = _load_manifest()
    payload = {
        **manifest,
        "runtime": _runtime_info(),
    }

    url = f"{settings.registry_url}/agents/register"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            _registered = True
            logger.info(
                "registry.registered",
                agent_name=settings.agent_name,
                environment=settings.environment,
                registry_url=settings.registry_url,
            )
    except Exception as exc:
        logger.warning(
            "registry.register_failed",
            error=str(exc),
            agent_name=settings.agent_name,
            environment=settings.environment,
        )


async def _heartbeat_loop(settings: Settings) -> None:
    """Send a heartbeat every 30 seconds until cancelled."""
    url = f"{settings.registry_url}/agents/{settings.agent_name}/heartbeat"
    while True:
        await asyncio.sleep(30)
        payload = {
            "status": "healthy",
            "uptime_seconds": round(time.monotonic() - _startup_time, 1),
            "active_threads": _get_active_thread_count(),
        }
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                logger.debug(
                    "registry.heartbeat_sent",
                    agent_name=settings.agent_name,
                    environment=settings.environment,
                )
        except Exception as exc:
            logger.warning(
                "registry.heartbeat_failed",
                error=str(exc),
                agent_name=settings.agent_name,
                environment=settings.environment,
            )


def _get_active_thread_count() -> int:
    """Return the count of active LangGraph threads.

    Imported lazily to avoid circular imports.
    """
    try:
        from agent.graph import get_active_threads
        return len(get_active_threads())
    except Exception:
        return 0


def start_heartbeat(settings: Settings) -> asyncio.Task:
    """Launch the heartbeat background task and return it."""
    global _heartbeat_task
    _heartbeat_task = asyncio.create_task(_heartbeat_loop(settings))
    logger.info(
        "registry.heartbeat_started",
        agent_name=settings.agent_name,
        environment=settings.environment,
    )
    return _heartbeat_task


async def deregister(settings: Settings) -> None:
    """Notify the registry that this agent instance is shutting down."""
    global _heartbeat_task, _registered

    # Cancel heartbeat first.
    if _heartbeat_task is not None:
        _heartbeat_task.cancel()
        try:
            await _heartbeat_task
        except asyncio.CancelledError:
            pass
        _heartbeat_task = None

    url = f"{settings.registry_url}/agents/{settings.agent_name}/deregister"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(url)
            resp.raise_for_status()
            _registered = False
            logger.info(
                "registry.deregistered",
                agent_name=settings.agent_name,
                environment=settings.environment,
            )
    except Exception as exc:
        logger.warning(
            "registry.deregister_failed",
            error=str(exc),
            agent_name=settings.agent_name,
            environment=settings.environment,
        )


def get_startup_time() -> float:
    return _startup_time


def is_registered() -> bool:
    return _registered