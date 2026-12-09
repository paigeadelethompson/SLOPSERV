"""Reasoning and answer text from LangChain messages."""

from __future__ import annotations

import re

from langchain_core.messages import BaseMessage

_THINK_TAGS = re.compile(
    r"<think(?:ing)?>(.*?)</think(?:ing)?>",
    re.IGNORECASE | re.DOTALL,
)


def reasoning_text(message: BaseMessage) -> str:
    """Reasoning carried by a message, from content blocks or provider metadata."""
    parts = [
        str(block.get("reasoning") or block.get("text") or "")
        for block in message.content_blocks
        if block.get("type") == "reasoning"
    ]
    if not parts:
        extra = message.additional_kwargs.get("reasoning_content") or message.additional_kwargs.get(
            "thinking"
        )
        if extra:
            parts.append(str(extra))
    parts.extend(_THINK_TAGS.findall(message.text))
    return "\n".join(part for part in parts if part)


def answer_text(message: BaseMessage) -> str:
    """The visible answer, with any inline think tags removed."""
    return _THINK_TAGS.sub("", message.text)
