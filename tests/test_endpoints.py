"""Tests for all API endpoints.

Uses FastAPI TestClient with mocked dependencies so no real AWS, registry,
or LLM calls are made.
"""

from __future__ import annotations

import os
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ── Patch heavy externals before importing the app ───────────────────

@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """Set required env vars so Settings can be constructed."""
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
def client(_env):
    """Create a TestClient with all platform side-effects mocked."""
    # Clear the lru_cache so each test gets fresh settings.
    from platform.config import get_settings
    get_settings.cache_clear()

    with patch("platform.config.Settings.overlay_parameter_store", return_value=None) as _ssm, \
         patch("platform.secrets.resolve_secrets", return_value=None), \
         patch("platform.registry.register", new_callable=AsyncMock) as _reg, \
         patch("platform.registry.start_heartbeat") as _hb, \
         patch("platform.registry.deregister", new_callable=AsyncMock), \
         patch("platform.tracing.setup_otel") as _otel, \
         patch("agent.graph.ChatBedrockConverse") as mock_llm_cls:

        # Make overlay return the settings object itself.
        from platform.config import get_settings as gs
        settings = gs()
        _ssm.return_value = settings

        # Stub the LLM so graph compilation doesn't need real Bedrock.
        mock_model = MagicMock()
        mock_model.bind_tools.return_value = mock_model
        mock_llm_cls.return_value = mock_model

        # Stub the tracer.
        _otel.return_value = MagicMock()

        from api.server import app
        with TestClient(app) as tc:
            yield tc

    # Clear cache after test.
    get_settings.cache_clear()


# ── Health ───────────────────────────────────────────────────────────

def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert "uptime_seconds" in body
    assert body["agent_name"] == "test-agent"
    assert body["version"] == "0.0.1"


# ── Ready ────────────────────────────────────────────────────────────

def test_ready(client):
    resp = client.get("/ready")
    # In test env registry/gateway are unreachable → 503 is expected.
    assert resp.status_code in (200, 503)
    body = resp.json()
    assert "status" in body
    assert "checks" in body


# ── Metrics ──────────────────────────────────────────────────────────

def test_metrics(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "agent_uptime_seconds" in resp.text


# ── Details ──────────────────────────────────────────────────────────

def test_details(client):
    resp = client.get("/details")
    assert resp.status_code == 200
    body = resp.json()
    assert "manifest" in body
    assert "runtime" in body
    assert "python_version" in body["runtime"]


# ── Capabilities ─────────────────────────────────────────────────────

def test_capabilities(client):
    resp = client.get("/capabilities")
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body, list)
    assert len(body) >= 1
    assert "slug" in body[0]
    assert "input_schema" in body[0]


# ── Config ───────────────────────────────────────────────────────────

def test_config_redacts_secrets(client):
    resp = client.get("/config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["langfuse_secret_key"] == "***"
    assert body["langfuse_public_key"] == "***"
    # Non-secret fields are not redacted.
    assert body["agent_name"] == "test-agent"


# ── Threads ──────────────────────────────────────────────────────────

def test_threads(client):
    resp = client.get("/threads")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


# ── Traces ───────────────────────────────────────────────────────────

def test_traces(client):
    resp = client.get("/traces")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_traces_with_limit(client):
    resp = client.get("/traces?limit=5")
    assert resp.status_code == 200


# ── Invoke ───────────────────────────────────────────────────────────

def test_invoke(client):
    """Invoke with a mocked LLM that returns a plain text response."""
    from langchain_core.messages import AIMessage

    mock_response = AIMessage(content="Hello from the mock LLM!")

    with patch("agent.graph.invoke_graph") as mock_invoke:
        mock_invoke.return_value = {
            "output": "Hello from the mock LLM!",
            "thread_id": "tid-123",
            "trace_id": "trace-456",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        resp = client.post("/invoke", json={"input": "Hi there"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["output"] == "Hello from the mock LLM!"
    assert "thread_id" in body
    assert "trace_id" in body
    assert body["usage"]["input_tokens"] == 10


# ── Shutdown ─────────────────────────────────────────────────────────

def test_shutdown(client):
    with patch("platform.registry.deregister", new_callable=AsyncMock):
        resp = client.post("/shutdown")
    assert resp.status_code == 200
    assert resp.json()["status"] == "shutting_down"


# ── Request ID middleware ────────────────────────────────────────────

def test_request_id_header(client):
    resp = client.get("/health")
    assert "x-request-id" in resp.headers