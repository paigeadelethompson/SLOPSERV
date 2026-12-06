"""Context summarization for long sessions."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from sopel_ai.harness.prompts import (
    SUMMARY_SYSTEM_PROMPT,
    build_combine_summary_prompt,
    build_summary_prompt,
)

SUMMARY_CHUNK_TOKENS = 6000
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_tokens(text: str) -> int:
    """Cheap token estimate used until a model reports an exact count."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def message_text(message: AnyMessage) -> str:
    """Extract plain text from a LangChain message."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            value = block.get("text") or block.get("content")
            if value:
                parts.append(str(value))
    return " ".join(parts)


def estimate_messages_tokens(messages: Iterable[AnyMessage], *, extra: str = "") -> int:
    total = estimate_tokens(extra)
    for message in messages:
        total += estimate_tokens(message_text(message)) + MESSAGE_OVERHEAD_TOKENS
    return total


def format_transcript(messages: Iterable[AnyMessage]) -> str:
    """Format messages for a summary prompt."""
    lines: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        elif isinstance(message, ToolMessage):
            role = f"tool:{message.name or 'tool'}"
        elif isinstance(message, SystemMessage):
            role = "system"
        else:
            role = message.type
        text = message_text(message).strip()
        if text:
            lines.append(f"[{role}] {text}")
    return "\n".join(lines)


def chunk_messages(
    messages: list[AnyMessage], *, max_tokens: int = SUMMARY_CHUNK_TOKENS
) -> Iterator[list[AnyMessage]]:
    """Group messages into chunks that fit a summarization budget."""
    current: list[AnyMessage] = []
    total = 0
    for message in messages:
        cost = estimate_tokens(message_text(message)) + MESSAGE_OVERHEAD_TOKENS
        if current and total + cost > max_tokens:
            yield current
            current = []
            total = 0
        current.append(message)
        total += cost
    if current:
        yield current


def _response_text(response: AnyMessage) -> str:
    return message_text(response).strip()


def summarize_context(
    model: BaseChatModel,
    existing_summary: str,
    messages: list[AnyMessage],
    *,
    target_tokens: int = 2048,
    chunk_tokens: int = SUMMARY_CHUNK_TOKENS,
) -> str:
    """Summarize messages, using map-reduce when they exceed one chunk."""
    chunks = list(chunk_messages(messages, max_tokens=chunk_tokens))
    if not chunks:
        return existing_summary

    partials: list[str] = []
    for index, chunk in enumerate(chunks):
        prompt = build_summary_prompt(
            existing_summary if index == 0 else "",
            format_transcript(chunk),
            target_tokens=target_tokens,
        )
        response = model.invoke(
            [SystemMessage(content=SUMMARY_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        text = _response_text(response)
        if text:
            partials.append(text)

    if not partials:
        return existing_summary
    if len(partials) == 1:
        return partials[0]

    response = model.invoke(
        [
            SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
            HumanMessage(
                content=build_combine_summary_prompt(partials, target_tokens=target_tokens)
            ),
        ]
    )
    combined = _response_text(response)
    return combined or "\n\n".join(partials)
