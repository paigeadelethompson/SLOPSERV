"""Command dispatcher tests using lightweight IRC fakes."""

import re
from collections.abc import Iterator
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from sopel_ai.config import Settings
from sopel_ai.db.migrations import ensure_schema
from sopel_ai.plugin import PROMPT_PATTERN, handle_command
from sopel_ai.runtime import PluginRuntime, build_runtime, set_runtime
from sopel_ai.sessions.manager import Identity


class FakeBot:
    def __init__(self, runtime: PluginRuntime) -> None:
        self.memory: dict[str, Any] = {}
        set_runtime(self, runtime)
        self.said: list[str] = []
        self.replied: list[str] = []

    def say(self, text: str) -> None:
        self.said.append(text)

    def reply(self, text: str) -> None:
        self.replied.append(text)


class FakeTrigger:
    def __init__(
        self,
        command: str,
        args: str = "",
        *,
        nick: str = "alice",
        account: str | None = None,
    ) -> None:
        self._groups = {1: command, 2: args or None}
        self.nick = nick
        self.account = account
        self.sender = "#chan"
        self.is_privmsg = False

    def group(self, index: int) -> str | None:
        return self._groups.get(index)


@pytest.fixture
def runtime(engine: Engine) -> Iterator[PluginRuntime]:
    ensure_schema(engine)
    runtime = build_runtime(network="net", settings=Settings(), engine=engine)
    try:
        yield runtime
    finally:
        runtime.close()


@pytest.fixture
def bot(runtime: PluginRuntime) -> FakeBot:
    return FakeBot(runtime)


def test_prompt_prefix_accepts_both_forms() -> None:
    pattern = re.compile(PROMPT_PATTERN)

    assert pattern.match(";suck a fuck").group(1) == "suck a fuck"  # type: ignore[union-attr]
    assert pattern.match("; suck a fuck").group(1) == "suck a fuck"  # type: ignore[union-attr]
    assert pattern.match(";;help") is None
    assert pattern.match(";") is None


def test_help_lists_registered_commands(bot: FakeBot) -> None:
    handle_command(bot, FakeTrigger("help"))  # type: ignore[arg-type]

    assert bot.said[0] == "Commands:"
    output = "\n".join(bot.said)
    assert ";;list_sessions" in output
    assert ";;share_session" in output


def test_new_and_list_sessions(bot: FakeBot, runtime: PluginRuntime) -> None:
    handle_command(bot, FakeTrigger("new_session", "alpha"))  # type: ignore[arg-type]
    assert "Created and switched to alpha" in bot.said[0]

    bot.said.clear()
    handle_command(bot, FakeTrigger("list_sessions"))  # type: ignore[arg-type]

    listing = "\n".join(bot.said)
    assert "* alpha" in listing
    assert "id=" in listing

    identity = Identity.from_user("net", "alice")
    assert runtime.session_manager.resolve(identity, "alpha").name == "alpha"


def test_use_session_and_session_info(bot: FakeBot, runtime: PluginRuntime) -> None:
    manager = runtime.session_manager
    identity = Identity.from_user("net", "alice")
    manager.create(identity, "alpha")
    manager.create(identity, "beta")

    handle_command(bot, FakeTrigger("use_session", "alpha"))  # type: ignore[arg-type]
    assert "Switched to alpha" in bot.said[0]

    bot.said.clear()
    handle_command(bot, FakeTrigger("session_info"))  # type: ignore[arg-type]
    info = "\n".join(bot.said)
    assert "Session: alice/alpha" in info
    assert "Your role: owner" in info
    assert "Members: alice" in info


def test_share_and_unshare(bot: FakeBot, runtime: PluginRuntime) -> None:
    handle_command(bot, FakeTrigger("new_session", "notes"))  # type: ignore[arg-type]

    bot.said.clear()
    handle_command(bot, FakeTrigger("share_session", "notes bob"))  # type: ignore[arg-type]
    assert bot.said == ["Shared alice/notes with bob."]
    session = runtime.session_manager.resolve(Identity.from_user("net", "alice"), "notes")
    assert (
        runtime.session_manager.role_for(Identity.from_user("net", "bob"), session.id) == "editor"
    )

    bot.said.clear()
    handle_command(bot, FakeTrigger("unshare_session", "notes bob"))  # type: ignore[arg-type]
    assert "Revoked bob's access" in bot.said[0]


def test_shared_user_can_switch(bot: FakeBot, runtime: PluginRuntime) -> None:
    manager = runtime.session_manager
    alice = Identity.from_user("net", "alice")
    manager.create(alice, "notes")
    manager.share(alice, "notes", "bob")

    bob_bot = FakeBot(runtime)
    handle_command(  # type: ignore[arg-type]
        bob_bot, FakeTrigger("use_session", "alice/notes", nick="bob")
    )

    assert "Switched to alice/notes" in bob_bot.said[0]


def test_delete_requires_confirmation(bot: FakeBot) -> None:
    handle_command(bot, FakeTrigger("new_session", "doomed"))  # type: ignore[arg-type]

    handle_command(bot, FakeTrigger("delete_session", "doomed"))  # type: ignore[arg-type]
    assert "usage:" in bot.replied[-1]

    handle_command(bot, FakeTrigger("delete_session", "doomed confirm"))  # type: ignore[arg-type]
    assert bot.said[-1] == "Deleted alice/doomed."


def test_unknown_command_and_missing_argument(bot: FakeBot) -> None:
    handle_command(bot, FakeTrigger("nope"))  # type: ignore[arg-type]
    assert "unknown command" in bot.replied[-1]

    handle_command(bot, FakeTrigger("use_session"))  # type: ignore[arg-type]
    assert "usage:" in bot.replied[-1]
