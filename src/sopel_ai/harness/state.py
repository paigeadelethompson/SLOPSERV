"""LangGraph state for one IRC agent session."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """State carried through the agent graph and its checkpoints."""

    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str
    network: str
    channel: str
    nick: str
    model: str
    turn_id: str
    summary: str
    system_prompt: str
    context_limit: int
    context_tokens: int
    needs_compaction: bool
    tools_enabled: bool
