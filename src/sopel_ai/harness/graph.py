"""The LangGraph agent loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from sopel_ai.config import Settings
from sopel_ai.db.repositories import SessionRepository
from sopel_ai.harness.models import ChatModelProvider, extract_token_usage
from sopel_ai.harness.retry import invoke_with_retry
from sopel_ai.harness.state import AgentState
from sopel_ai.harness.summarize import (
    estimate_messages_tokens,
    estimate_tokens,
    message_text,
    summarize_context,
)


@dataclass(frozen=True)
class GraphDependencies:
    """Services used by graph nodes."""

    settings: Settings
    models: ChatModelProvider
    sessions: SessionRepository
    tools: Sequence[BaseTool] = ()


def _context_messages(state: AgentState, settings: Settings) -> list[AnyMessage]:
    messages = list(state.get("messages", []))
    summary = state.get("summary", "")
    system_prompt = state.get("system_prompt", "")

    if summary:
        messages = messages[-settings.summary_keep_messages :]
        system_prompt = f"{system_prompt}\n\nRunning summary:\n{summary}"

    limit = max(
        256,
        state.get("context_limit", 8192) - settings.context_reserve_tokens,
    )
    while messages and estimate_messages_tokens(messages, extra=system_prompt) > limit:
        messages = messages[1:]

    result: list[AnyMessage] = []
    if system_prompt:
        result.append(SystemMessage(content=system_prompt))
    result.extend(messages)
    return result


def build_graph(
    dependencies: GraphDependencies,
    checkpointer: BaseCheckpointSaver[str],
) -> CompiledStateGraph[AgentState, Any, AgentState, AgentState]:
    """Compile the agent graph."""
    settings = dependencies.settings
    tools = list(dependencies.tools)

    def prepare(state: AgentState) -> AgentState:
        session = dependencies.sessions.get(state["session_id"])
        summary = session.summary if session is not None else state.get("summary", "")
        context_limit = state.get("context_limit") or 8192
        estimated = estimate_messages_tokens(
            state.get("messages", []),
            extra=f"{state.get('system_prompt', '')}{summary}",
        )
        threshold = (
            int(context_limit * settings.auto_summary_threshold) - settings.context_reserve_tokens
        )
        needs_compaction = (
            estimated > threshold
            and len(state.get("messages", [])) > settings.summary_keep_messages + 1
        )
        return {"summary": summary, "needs_compaction": needs_compaction}

    def compact(state: AgentState) -> AgentState:
        messages = list(state.get("messages", []))
        keep = settings.summary_keep_messages
        older = messages[:-keep] if len(messages) > keep else []
        if not older:
            return {"needs_compaction": False}

        model = dependencies.models.get(state["model"])
        summary = summarize_context(
            model,
            state.get("summary", ""),
            older,
            target_tokens=settings.summary_target_tokens,
        )
        dependencies.sessions.set_summary(state["session_id"], summary, estimate_tokens(summary))
        return {"summary": summary, "needs_compaction": False}

    def agent(state: AgentState) -> AgentState:
        model = dependencies.models.get(state["model"])
        runnable = model.bind_tools(tools) if state.get("tools_enabled") and tools else model
        response = invoke_with_retry(runnable, _context_messages(state, settings))
        return {"messages": [response]}

    def finalize(state: AgentState) -> AgentState:
        session_id = state["session_id"]
        session = dependencies.sessions.get(session_id)
        messages = list(state.get("messages", []))

        if session is not None and not session.title:
            first_user = next(
                (message for message in messages if isinstance(message, HumanMessage)),
                None,
            )
            if first_user is not None:
                dependencies.sessions.set_title(session_id, message_text(first_user).strip()[:80])

        last_ai = next(
            (message for message in reversed(messages) if isinstance(message, AIMessage)),
            None,
        )
        if last_ai is not None:
            usage = extract_token_usage(last_ai)
            if usage.prompt_tokens or usage.completion_tokens:
                dependencies.sessions.set_context_tokens(
                    session_id,
                    usage.prompt_tokens + usage.completion_tokens,
                )
        return {}

    def route_after_prepare(state: AgentState) -> Literal["compact", "agent"]:
        return "compact" if state.get("needs_compaction") else "agent"

    def route_after_agent(state: AgentState) -> Literal["tools", "finalize"]:
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and last.tool_calls and tools:
            return "tools"
        return "finalize"

    builder: StateGraph[AgentState] = StateGraph(AgentState)
    builder.add_node("prepare", prepare)
    builder.add_node("compact", compact)
    builder.add_node("agent", agent)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "prepare")
    builder.add_conditional_edges(
        "prepare",
        route_after_prepare,
        {"compact": "compact", "agent": "agent"},
    )
    builder.add_edge("compact", "agent")

    if tools:
        builder.add_node("tools", ToolNode(tools))
        builder.add_edge("tools", "agent")
        builder.add_conditional_edges(
            "agent",
            route_after_agent,
            {"tools": "tools", "finalize": "finalize"},
        )
    else:
        builder.add_edge("agent", "finalize")

    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)
