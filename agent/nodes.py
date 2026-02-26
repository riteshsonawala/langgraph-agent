"""Graph node implementations for the ReAct agent.

Each function in this module is a LangGraph node.  A node receives
the current ``AgentState``, performs work, and returns a partial state
update (typically new messages) that LangGraph merges back in.
"""

from __future__ import annotations

from typing import Any

import structlog
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from agent.state import AgentState

logger = structlog.get_logger(__name__)


def call_model(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Invoke the LLM with the current message history.

    The ``model`` runnable is injected via the graph's configurable
    field so this node stays decoupled from any specific provider.
    """
    model = config["configurable"]["model"]
    thread_id = state.get("thread_id", "")

    logger.info(
        "node.call_model.start",
        thread_id=thread_id,
        message_count=len(state["messages"]),
        agent_name=config.get("metadata", {}).get("agent_name", ""),
        environment=config.get("metadata", {}).get("environment", ""),
    )

    response: AIMessage = model.invoke(state["messages"], config=config)

    logger.info(
        "node.call_model.end",
        thread_id=thread_id,
        has_tool_calls=bool(response.tool_calls),
        agent_name=config.get("metadata", {}).get("agent_name", ""),
        environment=config.get("metadata", {}).get("environment", ""),
    )

    return {"messages": [response]}


def call_tools(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Execute every tool call requested by the most recent AI message.

    The ``tools_by_name`` mapping is injected via configurable fields
    so new tools can be added without modifying this node.
    """
    tools_by_name: dict = config["configurable"]["tools_by_name"]
    thread_id = state.get("thread_id", "")
    last_message: AIMessage = state["messages"][-1]

    tool_messages: list[ToolMessage] = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        logger.info(
            "node.call_tools.invoke",
            tool_name=tool_name,
            thread_id=thread_id,
            agent_name=config.get("metadata", {}).get("agent_name", ""),
            environment=config.get("metadata", {}).get("environment", ""),
        )

        tool_fn = tools_by_name.get(tool_name)
        if tool_fn is None:
            result = f"Error: unknown tool '{tool_name}'"
        else:
            try:
                result = tool_fn.invoke(tool_args, config=config)
            except Exception as exc:
                result = f"Error running tool '{tool_name}': {exc}"
                logger.error(
                    "node.call_tools.error",
                    tool_name=tool_name,
                    error=str(exc),
                    thread_id=thread_id,
                )

        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        )

    return {"messages": tool_messages}