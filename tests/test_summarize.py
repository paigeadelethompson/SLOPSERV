"""Summarization tests."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from sopel_ai.harness.summarize import (
    chunk_messages,
    estimate_messages_tokens,
    estimate_tokens,
    format_transcript,
    summarize_context,
)


def test_estimate_and_format_transcript() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    messages = [
        HumanMessage(content="hello"),
        AIMessage(content="hi"),
        ToolMessage(content="result", tool_call_id="1", name="shell"),
    ]
    transcript = format_transcript(messages)

    assert "[user] hello" in transcript
    assert "[assistant] hi" in transcript
    assert "[tool:shell] result" in transcript
    assert estimate_messages_tokens(messages) > 0


def test_chunk_messages_respects_budget() -> None:
    messages = [HumanMessage(content="x" * 400) for _ in range(5)]
    chunks = list(chunk_messages(messages, max_tokens=200))

    assert len(chunks) > 1
    assert sum(len(chunk) for chunk in chunks) == len(messages)


def test_summarize_single_chunk() -> None:
    model = FakeListChatModel(responses=["short summary"])

    summary = summarize_context(
        model,
        "old summary",
        [HumanMessage(content="new fact")],
    )

    assert summary == "short summary"


def test_summarize_map_reduce() -> None:
    model = FakeListChatModel(responses=["part one", "part two", "combined"])
    messages = [HumanMessage(content="x" * 800) for _ in range(2)]

    summary = summarize_context(
        model,
        "",
        messages,
        chunk_tokens=200,
        target_tokens=100,
    )

    assert summary == "combined"


def test_summarize_without_messages_keeps_existing() -> None:
    model = FakeListChatModel(responses=[])

    assert summarize_context(model, "existing", []) == "existing"


def test_summarize_empty_model_output_falls_back() -> None:
    model = FakeListChatModel(responses=[""])
    summary = summarize_context(model, "existing", [HumanMessage(content="hi")])

    assert summary == "existing"
