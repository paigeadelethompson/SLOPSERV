"""Streaming event translation tests."""

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from sopel_ai.harness.runner import TurnStatus
from sopel_ai.harness.streaming import AgentStream
from sopel_ai.rendering.reasoning import ReasoningBuffer


class FakeSink:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        self.lines.append(text)


def test_stream_reasoning_tools_and_visible_text() -> None:
    sink = FakeSink()
    status = TurnStatus(turn_id="turn", nick="alice", model="m", started_at=0.0)
    stream = AgentStream(
        sink,
        reasoning=ReasoningBuffer(flush_interval=0.0),
        status=status,
    )

    stream.consume(
        (
            "messages",
            (
                AIMessageChunk(
                    content="hello",
                    additional_kwargs={"reasoning_content": "thinking\n"},
                ),
                {"langgraph_node": "agent"},
            ),
        )
    )
    assert status.node == "agent"
    assert any("\x0314" in line for line in sink.lines)

    stream.consume(
        (
            "updates",
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "sandbox_exec",
                                    "args": {"code": "1 + 1"},
                                    "id": "call-1",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    ]
                }
            },
        )
    )
    assert status.tool == "sandbox_exec"
    assert any("sandbox_exec" in line for line in sink.lines)

    stream.consume(("updates", {"tools": {"messages": []}}))
    assert status.tool is None

    result = stream.finish()
    assert result.visible == "hello"
    assert result.tool_calls == ("sandbox_exec",)


def test_stream_renders_tool_error_in_red() -> None:
    sink = FakeSink()
    status = TurnStatus(turn_id="turn", nick="alice", model="m", started_at=0.0)
    stream = AgentStream(
        sink,
        reasoning=ReasoningBuffer(flush_interval=0.0),
        status=status,
    )

    stream.consume(
        (
            "updates",
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="browser open timed out after 60s",
                            tool_call_id="call-1",
                            name="browser_open",
                            status="error",
                        )
                    ]
                }
            },
        )
    )

    assert len(sink.lines) == 1
    assert sink.lines[0].startswith("\x0304")
    assert "browser_open" in sink.lines[0]
    assert "✗" in sink.lines[0]


def test_stream_ignores_successful_tool_messages() -> None:
    sink = FakeSink()
    status = TurnStatus(turn_id="turn", nick="alice", model="m", started_at=0.0)
    stream = AgentStream(
        sink,
        reasoning=ReasoningBuffer(flush_interval=0.0),
        status=status,
    )

    stream.consume(
        (
            "updates",
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="Example Domain",
                            tool_call_id="call-1",
                            name="browser_open",
                        )
                    ]
                }
            },
        )
    )

    assert sink.lines == []
