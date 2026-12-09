"""Consume LangGraph stream events and emit IRC progress."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from sopel_ai.harness.reasoning import answer_text, reasoning_text
from sopel_ai.harness.runner import OutputSink, TurnStatus
from sopel_ai.rendering.reasoning import ReasoningBuffer, render_tool_breadcrumb


@dataclass(frozen=True)
class StreamResult:
    """What the stream produced besides live progress."""

    visible: str = ""
    tool_calls: tuple[str, ...] = ()


class AgentStream:
    """Translate LangGraph message/update events into IRC lines."""

    def __init__(
        self,
        output: OutputSink,
        *,
        reasoning: ReasoningBuffer,
        status: TurnStatus,
        line_length: int | None = None,
    ) -> None:
        self._output = output
        self._reasoning = reasoning
        self._status = status
        self._line_length = line_length
        self._visible: list[str] = []
        self._tool_calls: list[str] = []

    def consume(self, event: Any) -> None:
        if not isinstance(event, tuple) or len(event) != 2:
            return
        mode, data = event
        if mode == "messages":
            self._messages(data)
        elif mode == "updates":
            self._updates(data)

    def finish(self) -> StreamResult:
        for line in self._reasoning.flush(force=True):
            self._output.say(line)
        return StreamResult(
            visible="".join(self._visible),
            tool_calls=tuple(self._tool_calls),
        )

    def _messages(self, data: Any) -> None:
        if not isinstance(data, tuple) or len(data) != 2:
            return
        chunk, metadata = data
        if not isinstance(chunk, BaseMessage):
            return
        if isinstance(metadata, dict):
            node = metadata.get("langgraph_node")
            if isinstance(node, str):
                self._status.node = node

        reasoning = reasoning_text(chunk)
        if reasoning:
            for line in self._reasoning.add(reasoning):
                self._output.say(line)
        visible = answer_text(chunk)
        if visible:
            self._visible.append(visible)

    def _updates(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        for node, update in data.items():
            self._status.node = str(node)
            if not isinstance(update, dict):
                continue
            messages = update.get("messages")
            if not isinstance(messages, list):
                continue
            for message in messages:
                if isinstance(message, ToolMessage):
                    if message.status == "error":
                        detail = " ".join(str(message.content).split())[:80]
                        for line in render_tool_breadcrumb(
                            message.name or "tool",
                            f"✗ {detail}",
                            line_length=self._line_length,
                            color=4,
                        ):
                            self._output.say(line)
                    continue
                if not isinstance(message, AIMessage):
                    continue
                for call in message.tool_calls:
                    name = str(call.get("name") or "tool")
                    args = call.get("args") or {}
                    detail = " ".join(json.dumps(args, ensure_ascii=False, default=str).split())
                    for line in render_tool_breadcrumb(
                        name, detail[:60], line_length=self._line_length
                    ):
                        self._output.say(line)
                    self._tool_calls.append(name)
                    self._status.tool = name
            if node == "tools":
                self._status.tool = None
