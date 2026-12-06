"""Execute queued turns through the LangGraph harness."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from sopel_ai.config import Settings
from sopel_ai.db.repositories import MessageRepository, SessionRepository
from sopel_ai.harness.models import (
    ChatModelProvider,
    OllamaError,
    OllamaModelCatalog,
    extract_token_usage,
    resolve_context_length,
)
from sopel_ai.harness.prompts import build_system_prompt
from sopel_ai.harness.reasoning import split_reasoning
from sopel_ai.harness.runner import TurnRequest, TurnStatus
from sopel_ai.harness.state import AgentState
from sopel_ai.harness.streaming import AgentStream
from sopel_ai.harness.summarize import estimate_tokens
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
        graph: CompiledStateGraph[AgentState, Any, AgentState, AgentState],
        *,
        settings: Settings,
        models: ChatModelProvider,
        catalog: OllamaModelCatalog,
        sessions: SessionRepository,
        messages: MessageRepository,
        tools: Sequence[BaseTool] = (),
    ) -> None:
        self._graph = graph
        self._settings = settings
        self._models = models
        self._catalog = catalog
        self._sessions = sessions
        self._messages = messages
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
        max_bytes = self._settings.max_reply_bytes or 400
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

        before = self._graph.get_state(config)
        before_count = len(before.values.get("messages", [])) if before.values else 0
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
            token_count=estimate_tokens(request.text),
        )

        agent_stream = AgentStream(
            request.output,
            reasoning=ReasoningBuffer(
                max_bytes=max_bytes,
                color=self._settings.reasoning_color,
                prefix=self._settings.reasoning_prefix,
                flush_interval=self._settings.reasoning_flush_interval,
                max_lines=self._settings.reasoning_max_lines,
            ),
            status=status,
            max_bytes=max_bytes,
        )
        input_state: AgentState = {
            "messages": [HumanMessage(content=user_text)],
            "session_id": request.session_id,
            "network": request.network,
            "channel": request.channel,
            "nick": request.nick,
            "model": request.model,
            "turn_id": status.turn_id,
            "system_prompt": build_system_prompt(
                self._settings,
                nick=request.nick,
                model=request.model,
                tools_enabled=tools_enabled,
            ),
            "context_limit": context_limit,
            "context_tokens": session.context_tokens,
            "tools_enabled": tools_enabled,
        }
        stream_modes: list[Literal["messages", "updates"]] = [
            "messages",
            "updates",
        ]
        events = self._graph.stream(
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
            self._repair_tool_calls(config)
            return

        final_state = self._graph.get_state(config)
        messages = final_state.values.get("messages", []) if final_state.values else []
        final = self._last_answer(messages[before_count:])
        if final is None:
            return

        split = split_reasoning(final)
        if split.visible:
            for line in render_markdown(split.visible, max_bytes=max_bytes):
                request.output.say(line)
        usage = extract_token_usage(final)
        if split.visible:
            status_line = format_turn_status(
                model=request.model,
                elapsed=max(0.0, time.monotonic() - status.started_at),
                completion_tokens=usage.completion_tokens,
                prompt_tokens=usage.prompt_tokens,
                context_limit=context_limit,
            )
            for line in render_plain(
                status_line,
                max_bytes=max_bytes,
                style=IrcStyle(fg=14),
            ):
                request.output.say(line)
        if usage.prompt_tokens or usage.completion_tokens:
            self._sessions.set_context_tokens(
                request.session_id,
                usage.prompt_tokens + usage.completion_tokens,
            )
        self._messages.append(
            request.session_id,
            "assistant",
            split.visible,
            reasoning=split.reasoning or None,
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

    @staticmethod
    def _last_answer(messages: list[Any]) -> AIMessage | None:
        for message in reversed(messages):
            if isinstance(message, AIMessage) and not message.tool_calls:
                return message
        return None

    def _repair_tool_calls(self, config: RunnableConfig) -> None:
        snapshot = self._graph.get_state(config)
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
        self._graph.update_state(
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
