"""LangGraph agent state definition.

The AgentState TypedDict is the single schema for data flowing through
every node in the graph.  LangGraph uses the ``messages`` key with its
built-in ``add_messages`` reducer so that each node can append to the
conversation history without overwriting previous messages.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """State carried through every node in the LangGraph graph.

    Attributes:
        messages:   Conversation message list (uses add_messages reducer).
        thread_id:  Unique conversation thread identifier.
        metadata:   Arbitrary key-value metadata attached by the caller.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    thread_id: str
    metadata: dict[str, Any]