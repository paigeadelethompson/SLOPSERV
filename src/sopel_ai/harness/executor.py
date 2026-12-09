"""Execute queued turns through the LangGraph harness."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from sopel_ai.config import Settings
from sopel_ai.db.repositories import MessageRepository, SessionRepository
from sopel_ai.harness.graph import build_agent, extract_summary
from sopel_ai.harness.models import (
    ChatModelProvider,
    OllamaError,
    OllamaModelCatalog,
    extract_token_usage,
    resolve_context_length,
)
from sopel_ai.harness.prompts import build_system_prompt
from sopel_ai.harness.reasoning import answer_text, reasoning_text
from sopel_ai.harness.runner import TurnRequest, TurnStatus
from sopel_ai.harness.state import AgentState
from sopel_ai.harness.streaming import AgentStream
from sopel_ai.logging import get_plugin_logger, log_event
from sopel_ai.rendering.irc import IrcStyle
from sopel_ai.rendering.markdown import render_markdown, render_plain
from sopel_ai.rendering.reasoning import ReasoningBuffer

LOGGER = get_plugin_logger(__name__)


def _format_context_amount(tokens: int) -> str:
    if tokens < 1024:
        return str(tokens)
    value = f"{tokens / 1024:.1f}".rstrip("0").rstrip(".")
    return f"{value}k"


def format_turn_status(
    *,
    model: str,
    elapsed: float,
    completion_tokens: int,
    prompt_tokens: int,
    context_limit: int,
) -> str:
    """Build the end-of-turn status line."""
    used = max(0, prompt_tokens + completion_tokens)
    rate = completion_tokens / elapsed if elapsed > 0 else 0.0
    percent = round(used * 100 / context_limit) if context_limit > 0 else 0
    return (
        f"{model} - {elapsed:.1f}s - {rate:.1f} tok/s "
        f"{_format_context_amount(used)} ({percent}%) of "
        f"{_format_context_amount(context_limit) if context_limit > 0 else '?'}"
    )


class AgentExecutor:
    """Turn handler that streams a graph run and persists its result."""

    def __init__(
        self,
        *,
        settings: Settings,
        models: ChatModelProvider,
        catalog: OllamaModelCatalog,
        sessions: SessionRepository,
        messages: MessageRepository,
        checkpointer: BaseCheckpointSaver[str],
        tools: Sequence[BaseTool] = (),
    ) -> None:
        self._settings = settings
        self._models = models
        self._catalog = catalog
        self._sessions = sessions
        self._messages = messages
        self._checkpointer = checkpointer
        self._tools = list(tools)

    def __call__(
        self,
        request: TurnRequest,
        cancel: threading.Event,
        status: TurnStatus,
    ) -> None:
        session = self._sessions.get(request.session_id)
        if session is None:
            request.output.say("That session no longer exists.")
            return
        try:
            info = self._catalog.get_model(request.model)
        except (OllamaError, LookupError) as exc:
            request.output.say(f"Model unavailable: {exc}")
            return

        context_limit = resolve_context_length(self._settings, info)
        tools_enabled = info.tool_support is not False and bool(self._tools)
        try:
            model = self._models.get(request.model)
        except (OllamaError, LookupError) as exc:
            request.output.say(f"Model unavailable: {exc}")
            return
        agent = build_agent(
            model=model,
            tools=self._tools if tools_enabled else [],
            settings=self._settings,
            checkpointer=self._checkpointer,
            system_prompt=build_system_prompt(
                self._settings,
                nick=request.nick,
                model=request.model,
                tools_enabled=tools_enabled,
            ),
            context_limit=context_limit,
            on_complete=self._persist_turn(request.session_id),
        )
        log_event(
            LOGGER,
            "turn_start",
            session_id=request.session_id,
            channel=request.channel,
            nick=request.nick,
            model=request.model,
            turn_id=status.turn_id,
        )
        config: RunnableConfig = {
            "configurable": {
                "thread_id": request.session_id,
                "channel": request.channel,
            },
            "recursion_limit": self._settings.max_tool_iterations * 2 + 4,
            "run_name": f"irc:{request.channel}:{request.session_id[:8]}",
            "tags": ["sopel-ai", "irc"],
            "metadata": {
                "session_id": request.session_id,
                "network": request.network,
                "channel": request.channel,
                "nick": request.nick,
                "model": request.model,
                "turn_id": status.turn_id,
            },
        }

        user_text = (
            request.text
            if session.owner_nick == request.nick
            else f"[{request.nick}] {request.text}"
        )
        self._messages.append(
            request.session_id,
            "user",
            request.text,
            author_nick=request.nick,
            token_count=count_tokens_approximately([request.text]),
        )
        if not session.title:
            self._sessions.set_title(request.session_id, user_text.strip()[:80])

        agent_stream = AgentStream(
            request.output,
            reasoning=ReasoningBuffer(
                color=self._settings.reasoning_color,
                prefix=self._settings.reasoning_prefix,
                line_length=request.line_length,
                flush_interval=self._settings.reasoning_flush_interval,
                max_lines=self._settings.reasoning_max_lines,
            ),
            status=status,
            line_length=request.line_length,
        )
        input_state: AgentState = {"messages": [HumanMessage(content=user_text)]}
        stream_modes: list[Literal["messages", "updates"]] = [
            "messages",
            "updates",
        ]
        events = agent.stream(
            input_state,
            config=config,
            stream_mode=stream_modes,
        )
        try:
            for event in events:
                if cancel.is_set():
                    break
                agent_stream.consume(event)
        except Exception:
            LOGGER.exception("AI graph failed for session %s", request.session_id)
            request.output.say("The AI turn failed; details are in the bot log.")
            return
        finally:
            agent_stream.finish()
            close = getattr(events, "close", None)
            if close is not None:
                close()

        if cancel.is_set():
            self._repair_tool_calls(agent, config)
            return

        final_state = agent.get_state(config)
        messages = final_state.values.get("messages", []) if final_state.values else []
        final = self._last_answer(messages)
        if final is None:
            return

        reasoning = reasoning_text(final)
        answer = answer_text(final)
        if answer:
            for line in render_markdown(answer, line_length=request.line_length):
                request.output.say(line)
        usage = extract_token_usage(final)
        if answer:
            status_line = format_turn_status(
                model=request.model,
                elapsed=max(0.0, time.monotonic() - status.started_at),
                completion_tokens=usage.completion_tokens,
                prompt_tokens=usage.prompt_tokens,
                context_limit=context_limit,
            )
            for line in render_plain(
                status_line,
                line_length=request.line_length,
                style=IrcStyle(fg=14),
            ):
                request.output.say(line)
        self._messages.append(
            request.session_id,
            "assistant",
            answer,
            reasoning=reasoning or None,
            token_count=usage.completion_tokens,
        )
        log_event(
            LOGGER,
            "turn_done",
            session_id=request.session_id,
            turn_id=status.turn_id,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

    def _persist_turn(self, session_id: str) -> Callable[[list[AnyMessage]], None]:
        """Return the middleware hook that records the finished turn."""

        def persist(messages: list[AnyMessage]) -> None:
            summary = extract_summary(messages)
            if summary is not None:
                self._sessions.set_summary(
                    session_id,
                    summary,
                    count_tokens_approximately([summary]),
                )
            final = self._last_answer(messages)
            if final is None:
                return
            usage = extract_token_usage(final)
            if usage.prompt_tokens or usage.completion_tokens:
                self._sessions.set_context_tokens(
                    session_id,
                    usage.prompt_tokens + usage.completion_tokens,
                )

        return persist

    @staticmethod
    def _last_answer(messages: list[Any]) -> AIMessage | None:
        for message in reversed(messages):
            if isinstance(message, AIMessage) and not message.tool_calls:
                return message
        return None

    def _repair_tool_calls(
        self,
        agent: CompiledStateGraph[AgentState, Any, AgentState, AgentState],
        config: RunnableConfig,
    ) -> None:
        snapshot = agent.get_state(config)
        messages = snapshot.values.get("messages", []) if snapshot.values else []
        tool_ids = {
            message.tool_call_id for message in messages if isinstance(message, ToolMessage)
        }
        last_ai = next(
            (message for message in reversed(messages) if isinstance(message, AIMessage)),
            None,
        )
        if last_ai is None:
            return
        pending = [call for call in last_ai.tool_calls if call.get("id") not in tool_ids]
        if not pending:
            return
        agent.update_state(
            config,
            {
                "messages": [
                    ToolMessage(
                        content="Cancelled by user.",
                        tool_call_id=str(call.get("id")),
                        name=str(call.get("name") or "tool"),
                    )
                    for call in pending
                ]
            },
        )
