"""Tests for the LangGraph ReAct agent graph.

The LLM is fully mocked so these tests verify graph structure and
invocation flow without any real model calls.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from platform.config import Settings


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


def test_graph_invoke_returns_valid_response(settings):
    """Invoke the compiled graph with a mocked LLM and verify the output shape."""
    # Build a mock LLM that returns a plain AI message (no tool calls).
    mock_ai_response = AIMessage(content="Mocked response from LLM")
    mock_model = MagicMock()
    mock_model.invoke.return_value = mock_ai_response
    mock_model.bind_tools.return_value = mock_model

    with patch("agent.graph.ChatBedrockConverse", return_value=mock_model), \
         patch("platform.tracing.setup_otel", return_value=MagicMock()):

        from agent.graph import build_graph, invoke_graph

        compiled = build_graph(settings)
        thread_id = str(uuid.uuid4())

        result = invoke_graph(compiled, input_text="Hello", thread_id=thread_id)

    assert isinstance(result, dict)
    assert result["output"] == "Mocked response from LLM"
    assert result["thread_id"] == thread_id
    assert "trace_id" in result
    assert "usage" in result
    assert "input_tokens" in result["usage"]
    assert "output_tokens" in result["usage"]


def test_graph_creates_thread_entry(settings):
    """After invocation the thread should appear in get_active_threads."""
    mock_ai_response = AIMessage(content="Thread test")
    mock_model = MagicMock()
    mock_model.invoke.return_value = mock_ai_response
    mock_model.bind_tools.return_value = mock_model

    with patch("agent.graph.ChatBedrockConverse", return_value=mock_model), \
         patch("platform.tracing.setup_otel", return_value=MagicMock()):

        from agent.graph import build_graph, get_active_threads, invoke_graph

        compiled = build_graph(settings)
        tid = "thread-test-" + str(uuid.uuid4())[:8]
        invoke_graph(compiled, input_text="ping", thread_id=tid)

        threads = get_active_threads()
        assert tid in threads
        assert threads[tid]["message_count"] >= 1


def test_graph_handles_tool_calls(settings):
    """When the LLM returns tool calls the graph should route through call_tools."""
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{
            "id": "tc_1",
            "name": "get_current_time",
            "args": {},
        }],
    )
    # After tool execution the LLM is called again and returns final answer.
    final_msg = AIMessage(content="The time is 2025-01-01T00:00:00Z")

    mock_model = MagicMock()
    mock_model.bind_tools.return_value = mock_model
    # First call returns tool_call, second call returns final answer.
    mock_model.invoke.side_effect = [tool_call_msg, final_msg]

    with patch("agent.graph.ChatBedrockConverse", return_value=mock_model), \
         patch("platform.tracing.setup_otel", return_value=MagicMock()):

        from agent.graph import build_graph, invoke_graph

        compiled = build_graph(settings)
        result = invoke_graph(compiled, input_text="What time is it?", thread_id="tool-test")

    assert result["output"] == "The time is 2025-01-01T00:00:00Z"