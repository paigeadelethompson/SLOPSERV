"""RestrictedPython sandbox integration tests."""

import queue
import time
from collections.abc import Iterator

import pytest

from sopel_ai.sandbox.child import SandboxRuntime
from sopel_ai.sandbox.manager import SandboxManager


@pytest.fixture
def sandbox() -> Iterator[SandboxManager]:
    manager = SandboxManager(
        channel="#test",
        timeout=3,
        memory_mb=256,
        cpu_seconds=3,
    )
    try:
        yield manager
    finally:
        manager.close()


def test_persistent_namespace_and_output(sandbox: SandboxManager) -> None:
    first = sandbox.execute("x = 40\nprint('set')\nx + 2")
    assert first.ok, first.error
    assert first.stdout.strip() == "set"
    assert first.result == "42"

    second = sandbox.execute("x")
    assert second.ok
    assert second.result == "40"


def test_blocked_import(sandbox: SandboxManager) -> None:
    result = sandbox.execute("import os")

    assert not result.ok
    assert "ImportError" in result.error or "not allowed" in result.error


def test_timeout_kills_and_restarts(sandbox: SandboxManager) -> None:
    result = sandbox.execute("while True:\n    pass", timeout=0.5)
    assert result.timed_out

    after = sandbox.execute("1 + 1")
    assert after.ok
    assert after.result == "2"


def test_reset_discards_namespace(sandbox: SandboxManager) -> None:
    assert sandbox.execute("y = 1").ok
    sandbox.reset()
    result = sandbox.execute("y")

    assert not result.ok
    assert "NameError" in result.error


def test_file_and_network_access_are_denied(sandbox: SandboxManager) -> None:
    write = sandbox.execute("open('/tmp/sopel-ai-sandbox-test', 'w')")
    assert not write.ok

    network = sandbox.execute("import socket")
    assert not network.ok
    assert "ImportError" in network.error or "not allowed" in network.error


def test_outbound_messages_are_session_bound() -> None:
    seen: list[dict[str, object]] = []
    sandbox = SandboxManager(
        channel="#test",
        timeout=3,
        on_outbound=seen.append,
    )
    try:
        result = sandbox.execute(
            "bot.say('hello')\nbot.prompt('wake')",
            session_id="session-1",
        )
    finally:
        sandbox.close()

    assert result.ok, result.error
    assert [message["action"] for message in seen] == ["say", "prompt"]
    assert all(message["session_id"] == "session-1" for message in seen)


def test_tool_rpc_round_trip() -> None:
    sandbox = SandboxManager(
        channel="#test",
        timeout=3,
        on_tool=lambda name, args: f"{name}:{args['x']}",
    )
    try:
        result = sandbox.execute(
            "value = bot.tool('echo', x=7)\nvalue",
            session_id="session-1",
        )
    finally:
        sandbox.close()

    assert result.ok, result.error
    assert result.result == "'echo:7'"


def test_tool_rpc_error_is_reported() -> None:
    def fail(name: str, args: dict[str, object]) -> object:
        raise RuntimeError("tool exploded")

    sandbox = SandboxManager(channel="#test", timeout=3, on_tool=fail)
    try:
        result = sandbox.execute("bot.tool('bad')")
    finally:
        sandbox.close()

    assert not result.ok
    assert "RuntimeError: tool exploded" in result.error


def test_hook_channel_and_pattern_filters() -> None:
    runtime = SandboxRuntime(queue.Queue(), 100)
    seen: list[str] = []

    def handler(event: str, payload: dict[str, str]) -> None:
        seen.append(payload["text"])

    runtime.on("message", handler, channel="#test", pattern="hello")
    runtime.dispatch("message", {"channel": "#test", "text": "hello there"})
    runtime.dispatch("message", {"channel": "#other", "text": "hello there"})
    runtime.dispatch("message", {"channel": "#test", "text": "goodbye"})
    runtime.stop()

    assert seen == ["hello there"]


def test_event_hooks_and_background_tasks() -> None:
    seen: list[dict[str, object]] = []
    sandbox = SandboxManager(
        channel="#test",
        timeout=3,
        on_outbound=seen.append,
    )
    try:
        result = sandbox.execute(
            """
def handle(event, payload):
    bot.say(f"event:{payload}")

on("message", handle)

def task():
    bot.say("task ran")

spawn(task)
""",
            session_id="session-1",
        )
        assert result.ok, result.error
        assert sandbox.send_event("message", "hi")

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and len(seen) < 2:
            time.sleep(0.02)
    finally:
        sandbox.close()

    texts = {message.get("text") for message in seen}
    assert "task ran" in texts
    assert "event:hi" in texts
