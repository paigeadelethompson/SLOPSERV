"""Runner and tool registry tests."""

import threading
from typing import Any

from langchain_core.tools import tool

from sopel_ai.harness.runner import (
    RunnerPool,
    SessionRunner,
    TurnRequest,
)
from sopel_ai.harness.tools.registry import ToolRegistry
from sopel_ai.runtime import SlidingWindowLimiter


class FakeSink:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        self.lines.append(text)


def make_request(session_id: str = "session-1", output: Any = None) -> TurnRequest:
    return TurnRequest(
        session_id=session_id,
        network="net",
        channel="#chan",
        nick="alice",
        text="hello",
        model="fake",
        output=output or FakeSink(),
    )


def test_runner_executes_reports_and_cancels() -> None:
    started = threading.Event()
    release = threading.Event()
    cancel_seen: list[bool] = []

    def handler(request: TurnRequest, cancel: threading.Event, status: object) -> None:
        started.set()
        release.wait(2)
        cancel_seen.append(cancel.is_set())

    runner = SessionRunner("session-1", handler, max_queue=1)
    assert runner.submit(make_request())
    assert started.wait(2)
    assert runner.snapshot().running is not None

    assert runner.submit(make_request())
    assert not runner.submit(make_request())
    assert runner.snapshot().queued == 1

    assert runner.stop()
    release.set()
    runner.close()

    assert cancel_seen == [True]
    assert runner.snapshot().running is None


def test_runner_pool_limits_and_closes_sessions() -> None:
    started = threading.Event()
    release = threading.Event()

    def handler(request: TurnRequest, cancel: threading.Event, status: object) -> None:
        started.set()
        release.wait(2)

    pool = RunnerPool(handler, max_queue=1, max_runners=1)
    assert pool.submit(make_request())
    assert started.wait(2)
    assert pool.snapshot("session-1") is not None
    assert pool.snapshot("missing") is None

    assert pool.submit(make_request())
    assert not pool.submit(make_request())
    assert not pool.submit(make_request("session-2"))

    assert pool.stop("session-1")
    release.set()
    pool.close_session("session-1")
    assert pool.snapshot("session-1") is None
    pool.close()


def test_sliding_window_limiter() -> None:
    now = [0.0]
    limiter = SlidingWindowLimiter(limit=2, window=10, clock=lambda: now[0])

    assert limiter.allow("a")
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")

    now[0] = 11.0
    assert limiter.allow("a")


def test_runner_drops_output_after_stop() -> None:
    started = threading.Event()
    release = threading.Event()
    sink = FakeSink()

    def handler(request: TurnRequest, cancel: threading.Event, status: object) -> None:
        request.output.say("early")
        started.set()
        release.wait(2)
        request.output.say("late")

    runner = SessionRunner("session-1", handler)
    assert runner.submit(make_request(output=sink))
    assert started.wait(2)
    assert runner.stop()
    release.set()
    runner.close()

    assert sink.lines == ["early"]


def test_tool_registry() -> None:
    @tool
    def echo(text: str) -> str:
        """Echo text."""
        return text

    registry = ToolRegistry([echo])
    assert registry.names() == ["echo"]
    assert registry.get("echo") is echo
    assert registry.all() == [echo]

    try:
        registry.register(echo)
    except ValueError as exc:
        assert "already registered" in str(exc)
    else:
        raise AssertionError("duplicate registration should fail")

    assert registry.unregister("echo")
    assert not registry.unregister("echo")
    assert registry.names() == []
