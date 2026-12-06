"""Extract reasoning from LangChain model messages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage

_THINK_TAGS = re.compile(
    r"<think(?:ing)?>(.*?)</think(?:ing)?>",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class ReasoningSplit:
    """Reasoning text separated from the visible answer."""

    reasoning: str
    visible: str

    @property
    def has_reasoning(self) -> bool:
        return bool(self.reasoning)


def _split_content(
    content: str | list[str | dict[str, Any]],
) -> tuple[list[str], list[str]]:
    reasoning: list[str] = []
    visible: list[str] = []

    if isinstance(content, str):
        visible.append(content)
        return reasoning, visible

    for block in content:
        if isinstance(block, str):
            visible.append(block)
            continue
        if not isinstance(block, dict):
            visible.append(str(block))
            continue

        kind = str(block.get("type", "")).lower()
        if kind in {"thinking", "reasoning"}:
            value = block.get("thinking") or block.get("reasoning") or block.get("text") or ""
            reasoning.append(str(value))
        elif kind in {"text", "output_text"}:
            visible.append(str(block.get("text", "")))
        else:
            text = block.get("text")
            if text:
                visible.append(str(text))
    return reasoning, visible


def split_reasoning(message: BaseMessage) -> ReasoningSplit:
    """Separate reasoning blocks, reasoning metadata, and inline think tags."""
    reasoning, visible = _split_content(message.content)

    if not reasoning:
        extra = message.additional_kwargs.get("reasoning_content") or message.additional_kwargs.get(
            "thinking"
        )
        if extra:
            reasoning.append(str(extra))

    text = "".join(visible)
    tagged = _THINK_TAGS.findall(text)
    if tagged:
        reasoning.extend(tagged)
        text = _THINK_TAGS.sub("", text)

    return ReasoningSplit(
        reasoning="\n".join(part for part in reasoning if part).strip(),
        visible=text.strip(),
    )
