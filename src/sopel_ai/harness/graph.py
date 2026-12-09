"""The LangGraph agent loop, built on LangChain's ``create_agent``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain.agents.middleware.summarization import DEFAULT_SUMMARY_PROMPT
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from sopel_ai.config import Settings
from sopel_ai.harness.state import AgentState

SUMMARY_PREFIX = "Here is a summary of the conversation to date:"
SUMMARY_SOURCE = "summarization"


class ToolErrorMiddleware(AgentMiddleware):
    """Turn tool exceptions into error ToolMessages so the model can recover."""

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        try:
            return handler(request)
        except ToolException as exc:
            return ToolMessage(
                content=str(exc),
                tool_call_id=str(request.tool_call["id"]),
                name=str(request.tool_call["name"]),
                status="error",
            )


class TurnCompleteMiddleware(AgentMiddleware):
    """Hand the finished message list to the executor's persistence hook."""

    def __init__(self, on_complete: Callable[[list[AnyMessage]], None]) -> None:
        super().__init__()
        self._on_complete = on_complete

    def after_agent(self, state: AgentState, runtime: Runtime[Any]) -> None:
        del runtime
        self._on_complete(list(state.get("messages", [])))


def summary_prompt(settings: Settings) -> str:
    """Return the framework summary prompt with the configured size target."""
    return (
        DEFAULT_SUMMARY_PROMPT.rstrip()
        + f"\n\nKeep the extracted context under {settings.summary_target_tokens} tokens."
    )


def make_summarizer(
    model: BaseChatModel,
    settings: Settings,
    *,
    trigger_tokens: int,
) -> SummarizationMiddleware:
    """Build the framework summarizer for one turn's model and context size."""
    return SummarizationMiddleware(
        model=model,
        trigger=("tokens", max(1, trigger_tokens)),
        keep=("messages", settings.summary_keep_messages),
        summary_prompt=summary_prompt(settings),
    )


def build_agent(
    *,
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    settings: Settings,
    checkpointer: BaseCheckpointSaver[str],
    system_prompt: str,
    context_limit: int,
    on_complete: Callable[[list[AnyMessage]], None] | None = None,
) -> CompiledStateGraph[AgentState, Any, AgentState, AgentState]:
    """Compile the agent loop for one turn."""
    middleware: list[AgentMiddleware[Any, Any]] = [
        make_summarizer(
            model,
            settings,
            trigger_tokens=int(context_limit * settings.auto_summary_threshold),
        ),
        ToolErrorMiddleware(),
    ]
    if on_complete is not None:
        middleware.append(TurnCompleteMiddleware(on_complete))
    return create_agent(  # type: ignore[return-value]
        model=model,
        tools=list(tools),
        system_prompt=system_prompt,
        middleware=middleware,
        state_schema=AgentState,
        checkpointer=checkpointer,
    )


def extract_summary(messages: Sequence[AnyMessage]) -> str | None:
    """Return the latest middleware-generated summary, if any."""
    for message in reversed(messages):
        if (
            isinstance(message, HumanMessage)
            and message.additional_kwargs.get("lc_source") == SUMMARY_SOURCE
        ):
            return message.text.removeprefix(SUMMARY_PREFIX).strip()
    return None


def summarize_history(
    model: BaseChatModel,
    messages: Sequence[AnyMessage],
    settings: Settings,
) -> str | None:
    """Summarize a history on demand through the same middleware."""
    middleware = make_summarizer(model, settings, trigger_tokens=1)
    update = middleware.before_model({"messages": list(messages)}, Runtime(context=None))
    if not update:
        return None
    return extract_summary(update["messages"])
