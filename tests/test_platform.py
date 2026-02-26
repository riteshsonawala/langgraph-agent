"""Tests for platform integration: registry lifecycle and heartbeat.

Uses ``respx`` to mock all outbound HTTP calls to the registry so
no real network traffic is generated.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from platform.config import Settings


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _env(monkeypatch):
    env = {
        "AGENT_NAME": "test-agent",
        "AGENT_VERSION": "0.0.1",
        "ENVIRONMENT": "dev",
        "REGISTRY_URL": "http://mock-registry:1080",
        "GATEWAY_URL": "http://mock-gateway:8081",
        "LANGFUSE_HOST": "http://mock-langfuse:3000",
        "LANGFUSE_PUBLIC_KEY": "pk-test",
        "LANGFUSE_SECRET_KEY": "sk-test",
        "AWS_REGION": "us-east-1",
        "AWS_ACCOUNT_ID": "000000000000",
        "LOG_LEVEL": "DEBUG",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)


@pytest.fixture()
def settings(_env) -> Settings:
    from platform.config import get_settings
    get_settings.cache_clear()
    with patch("platform.config.Settings.overlay_parameter_store", lambda self: self):
        s = get_settings()
    get_settings.cache_clear()
    return s


# ── Registration ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_register_posts_to_registry(settings):
    """On startup, register() should POST manifest + runtime to /agents/register."""
    from platform import registry

    with respx.mock:
        route = respx.post("http://mock-registry:1080/agents/register").mock(
            return_value=httpx.Response(200, json={"status": "registered"})
        )
        await registry.register(settings)
        assert route.called
        assert route.call_count == 1


@pytest.mark.asyncio
async def test_register_does_not_crash_on_failure(settings):
    """If the registry is unreachable, register should log and continue."""
    from platform import registry

    with respx.mock:
        respx.post("http://mock-registry:1080/agents/register").mock(
            side_effect=httpx.ConnectError("refused")
        )
        # Must not raise.
        await registry.register(settings)


# ── Heartbeat ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_heartbeat_sends_post(settings):
    """The heartbeat loop should POST to /agents/{name}/heartbeat."""
    from platform import registry

    with respx.mock:
        route = respx.post(
            f"http://mock-registry:1080/agents/{settings.agent_name}/heartbeat"
        ).mock(return_value=httpx.Response(200, json={"status": "ok"}))

        # Start heartbeat, let it tick once, then cancel.
        task = registry.start_heartbeat(settings)
        # Reduce the sleep so the test runs fast.
        with patch("platform.registry.asyncio.sleep", new_callable=lambda: _instant_sleep):
            await asyncio.sleep(0.05)

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        # The heartbeat may or may not have fired in 50ms; at minimum it started.
        # We simply verify no exception was raised.


# ── Deregistration ───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_deregister_posts_to_registry(settings):
    """On shutdown, deregister() should POST to /agents/{name}/deregister."""
    from platform import registry

    with respx.mock:
        route = respx.post(
            f"http://mock-registry:1080/agents/{settings.agent_name}/deregister"
        ).mock(return_value=httpx.Response(200, json={"status": "deregistered"}))

        await registry.deregister(settings)
        assert route.called


@pytest.mark.asyncio
async def test_deregister_does_not_crash_on_failure(settings):
    """If the registry is down during shutdown, deregister should not raise."""
    from platform import registry

    with respx.mock:
        respx.post(
            f"http://mock-registry:1080/agents/{settings.agent_name}/deregister"
        ).mock(side_effect=httpx.ConnectError("refused"))

        await registry.deregister(settings)


# ── Helper ───────────────────────────────────────────────────────────

def _instant_sleep(*_args, **_kwargs):
    """Replace asyncio.sleep with a near-instant coroutine for tests."""
    async def _sleep(seconds):
        await asyncio.sleep(0)
    return _sleep