"""LangGraph state for one IRC agent session."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """State carried through the agent graph and its checkpoints."""

    messages: Annotated[list[AnyMessage], add_messages]
