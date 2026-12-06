"""Sopel entry point and command surface for the AI plugin."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from sopel import plugin
from sopel.logger import get_logger

from sopel_ai.config import AISection, load_settings
from sopel_ai.db.maintenance import run_retention
from sopel_ai.db.migrations import ensure_schema
from sopel_ai.db.repositories import SessionRecord
from sopel_ai.harness.models import (
    OllamaError,
    ensure_chat_model,
    format_context,
    format_model_line,
    resolve_context_length,
)
from sopel_ai.harness.runner import TurnRequest
from sopel_ai.harness.summarize import estimate_tokens, summarize_context
from sopel_ai.rendering.markdown import render_plain
from sopel_ai.runtime import (
    ChannelOutput,
    PluginRuntime,
    build_runtime,
    get_runtime,
    pop_runtime,
    set_runtime,
)
from sopel_ai.sessions.manager import Identity, normalize_nick

if TYPE_CHECKING:
    from sopel.bot import Sopel, SopelWrapper
    from sopel.trigger import Trigger

LOGGER = get_logger(__name__)
CommandHandler = Callable[..., None]

_COMMANDS: dict[str, CommandHandler] = {}
_COMMAND_HELP: dict[str, tuple[str, str]] = {}


def setup(bot: Sopel) -> None:
    """Initialize plugin state when Sopel loads the plugin."""
    bot.settings.define_section("ai", AISection)
    settings = load_settings(bot.settings.ai)
    ensure_schema(bot.db.engine)
    runtime = build_runtime(
        network=str(bot.settings.core.host),
        settings=settings,
        engine=bot.db.engine,
    )
    runtime.sandboxes.set_outbound_handler(
        lambda channel, message: _sandbox_outbound(bot, runtime, channel, message)
    )
    set_runtime(bot, runtime)


def shutdown(bot: Sopel) -> None:
    """Release plugin state when Sopel unloads the plugin."""
    runtime = pop_runtime(bot)
    if runtime is not None:
        runtime.close()


@plugin.interval(86400)
def cleanup_database(bot: Sopel) -> None:
    """Prune expired audit rows and orphaned checkpoint rows."""
    settings = load_settings(bot.settings.ai)
    run_retention(
        bot.db.engine,
        audit_retention_days=settings.sandbox_audit_retention_days,
    )


def _command(name: str, usage: str, description: str) -> Callable[[CommandHandler], CommandHandler]:
    def register(handler: CommandHandler) -> CommandHandler:
        _COMMANDS[name] = handler
        _COMMAND_HELP[name] = (usage, description)
        return handler

    return register


def _identity(trigger: Trigger, runtime: PluginRuntime) -> Identity:
    return Identity.from_user(runtime.network, trigger.nick, trigger.account)


def _session_label(session: SessionRecord, identity: Identity) -> str:
    if session.owner_nick == identity.nick:
        return session.name
    return f"{session.owner_nick}/{session.name}"


def _model_label(runtime: PluginRuntime, session: SessionRecord) -> str:
    return session.model or runtime.settings.default_model or "no model"


def _say_lines(bot: SopelWrapper, lines: list[str]) -> None:
    for line in lines:
        bot.say(line)


def _sandbox_outbound(
    bot: SopelWrapper,
    runtime: PluginRuntime,
    channel: str,
    message: dict[str, object],
) -> None:
    """Route sandbox-originated messages back into IRC or a session."""
    action = str(message.get("action", ""))
    text = str(message.get("text", ""))[:2000]
    output = ChannelOutput(bot, channel, runtime.send_lock)

    if action in {"say", "me", "notice"}:
        max_bytes = runtime.settings.max_reply_bytes or 400
        for line in render_plain(text, max_bytes=max_bytes):
            if not runtime.sandbox_limiter.allow(channel):
                LOGGER.warning("Sandbox output rate limit hit in %s", channel)
                return
            if action == "me":
                output.say(f"\x01ACTION {line}\x01")
            elif action == "notice":
                output.notice(line)
            else:
                output.say(line)
        return
    if action == "prompt":
        session_id = str(message.get("session_id") or "")
        session = runtime.sessions.get(session_id)
        if session is None:
            output.say("Sandbox prompt dropped: session not found.")
            return
        model = session.model or runtime.settings.default_model
        if not model:
            output.say("Sandbox prompt dropped: no model selected.")
            return
        request = TurnRequest(
            session_id=session.id,
            network=runtime.network,
            channel=channel,
            nick="sandbox",
            text=text,
            model=model,
            output=output,
        )
        if not runtime.runners.submit(request):
            output.say("Sandbox prompt dropped: session queue is full.")
    elif action == "emit":
        LOGGER.info("Sandbox emitted event %s", message.get("event"))
    elif action == "log":
        LOGGER.warning("Sandbox: %s", text)


@_command("help", ";;help", "show this help")
def _cmd_help(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    del trigger, runtime, args
    lines = ["Commands:"]
    for usage, description in sorted(_COMMAND_HELP.values()):
        lines.append(f"{usage} - {description}")
    _say_lines(bot, lines)


@_command(
    "new_session",
    ";;new_session [name]",
    "create and switch to a session",
)
def _cmd_new_session(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    name = args.strip() or f"session-{uuid4().hex[:6]}"
    session = runtime.session_manager.create(_identity(trigger, runtime), name)
    bot.say(f"Created and switched to {session.name} ({session.id[:8]}).")


@_command("list_sessions", ";;list_sessions", "list your sessions")
def _cmd_list_sessions(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    del args
    identity = _identity(trigger, runtime)
    active_id = runtime.sessions.get_active_id(identity.network, identity.nick)
    sessions = runtime.session_manager.list_sessions(identity)
    if not sessions:
        bot.say("No sessions yet; use ;;new_session or ; <prompt>.")
        return

    lines = ["Sessions:"]
    for session in sessions[:20]:
        marker = "*" if session.id == active_id else " "
        label = _session_label(session, identity)
        shared = " shared" if session.owner_nick != identity.nick else ""
        lines.append(
            f"{marker} {label} [{_model_label(runtime, session)}] "
            f"{session.message_count} msgs{shared} id={session.id[:8]}"
        )
    if len(sessions) > 20:
        lines.append(f"... and {len(sessions) - 20} more")
    _say_lines(bot, lines)


@_command("use_session", ";;use_session <name|owner/name|id>", "switch sessions")
def _cmd_use_session(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    if not args:
        bot.reply("usage: ;;use_session <name|owner/name|id>")
        return
    identity = _identity(trigger, runtime)
    session = runtime.session_manager.switch(identity, args)
    bot.say(f"Switched to {_session_label(session, identity)} [{_model_label(runtime, session)}].")


@_command(
    "delete_session",
    ";;delete_session <name|owner/name|id> confirm",
    "delete a session you own",
)
def _cmd_delete_session(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    parts = args.rsplit(maxsplit=1)
    if len(parts) != 2 or parts[1].lower() != "confirm":
        bot.reply("usage: ;;delete_session <name|owner/name|id> confirm")
        return
    session = runtime.session_manager.delete(_identity(trigger, runtime), parts[0])
    bot.say(f"Deleted {session.owner_nick}/{session.name}.")


@_command(
    "share_session",
    ";;share_session <name|owner/name|id> <nick>",
    "share a session you own",
)
def _cmd_share_session(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    reference, _, target = args.partition(" ")
    if not reference or not target:
        bot.reply("usage: ;;share_session <name|owner/name|id> <nick>")
        return
    session, normalized = runtime.session_manager.share(
        _identity(trigger, runtime), reference, target
    )
    bot.say(f"Shared {session.owner_nick}/{session.name} with {normalized}.")


@_command(
    "unshare_session",
    ";;unshare_session <name|owner/name|id> <nick>",
    "revoke a session share",
)
def _cmd_unshare_session(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    reference, _, target = args.partition(" ")
    if not reference or not target:
        bot.reply("usage: ;;unshare_session <name|owner/name|id> <nick>")
        return
    session, normalized, removed = runtime.session_manager.unshare(
        _identity(trigger, runtime), reference, target
    )
    if removed:
        bot.say(f"Revoked {normalized}'s access to {session.owner_nick}/{session.name}.")
    else:
        bot.say(f"{normalized} had no access to {session.owner_nick}/{session.name}.")


@_command(
    "rename_session",
    ";;rename_session <name|owner/name|id> <new-name>",
    "rename a session you own",
)
def _cmd_rename_session(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    reference, _, new_name = args.partition(" ")
    if not reference or not new_name:
        bot.reply("usage: ;;rename_session <name|owner/name|id> <new-name>")
        return
    session = runtime.session_manager.rename(_identity(trigger, runtime), reference, new_name)
    bot.say(f"Renamed session to {session.name}.")


@_command("session_info", ";;session_info [name|owner/name|id]", "session details")
def _cmd_session_info(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    identity = _identity(trigger, runtime)
    if args:
        session = runtime.session_manager.resolve(identity, args)
    else:
        session = runtime.session_manager.ensure_active(identity)

    role = runtime.session_manager.role_for(identity, session.id) or "none"
    members = [member.nick for member in runtime.sessions.list_members(session.id)]
    if session.owner_nick not in members:
        members.insert(0, session.owner_nick)

    _say_lines(
        bot,
        [
            f"Session: {session.owner_nick}/{session.name}",
            f"Id: {session.id}",
            f"Your role: {role}",
            f"Model: {_model_label(runtime, session)}",
            f"Messages: {session.message_count}",
            f"Context: {session.context_tokens} tokens (summary {session.summary_tokens})",
            f"Members: {', '.join(members)}",
            f"Archived: {'yes' if session.archived else 'no'}",
            f"Created: {session.created_at:%Y-%m-%d %H:%M} UTC",
            f"Updated: {session.updated_at:%Y-%m-%d %H:%M} UTC",
        ],
    )


@_command("list_models", ";;list_models [filter]", "list local models")
def _cmd_list_models(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    identity = _identity(trigger, runtime)
    session = runtime.session_manager.ensure_active(identity)
    current = session.model or runtime.settings.default_model
    output = ChannelOutput(bot, str(trigger.sender), runtime.send_lock)
    wanted = args.strip().lower()

    def work() -> None:
        try:
            models = runtime.catalog.list_models(force=True)
        except (OllamaError, LookupError) as exc:
            output.say(f"Model list failed: {exc}")
            return
        matching = [model for model in models if not wanted or wanted in model.name.lower()]
        if not matching:
            output.say("No models matched.")
            return
        for model in matching[:25]:
            output.say(format_model_line(model, current=model.name == current))
        if len(matching) > 25:
            output.say(f"... and {len(matching) - 25} more")

    if not runtime.commands.submit(work):
        bot.reply("Command queue is busy; try again.")


@_command("use_model", ";;use_model <name>", "select a model for this session")
def _cmd_use_model(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    if not args:
        bot.reply("usage: ;;use_model <name>")
        return
    identity = _identity(trigger, runtime)
    session = runtime.session_manager.ensure_active(identity)
    output = ChannelOutput(bot, str(trigger.sender), runtime.send_lock)
    reference = args.strip()

    def work() -> None:
        try:
            model = runtime.catalog.get_model(reference)
        except (OllamaError, LookupError) as exc:
            output.say(f"Model error: {exc}")
            return
        try:
            warning = ensure_chat_model(model)
        except LookupError as exc:
            output.say(str(exc))
            return
        runtime.sessions.set_model(session.id, model.name)
        output.say(f"Selected {model.name} (ctx {format_context(model.context_length)}).")
        if warning:
            output.say(warning)

    if not runtime.commands.submit(work):
        bot.reply("Command queue is busy; try again.")


@_command("summarize", ";;summarize", "compact the current session")
def _cmd_summarize(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    del args
    identity = _identity(trigger, runtime)
    session = runtime.session_manager.ensure_active(identity)
    model_name = session.model or runtime.settings.default_model
    if not model_name:
        bot.reply("No model selected; use ;;use_model or set default_model.")
        return
    output = ChannelOutput(bot, str(trigger.sender), runtime.send_lock)

    def work() -> None:
        history = runtime.messages.all(session.id)
        if not history:
            output.say("Nothing to summarize yet.")
            return
        keep = runtime.settings.summary_keep_messages
        older = history[:-keep] if len(history) > keep else history
        older_messages: list[AnyMessage] = [
            HumanMessage(content=item.content)
            if item.role == "user"
            else AIMessage(content=item.content)
            for item in older
        ]
        try:
            model = runtime.models.get(model_name)
            summary = summarize_context(
                model,
                session.summary,
                older_messages,
                target_tokens=runtime.settings.summary_target_tokens,
            )
        except Exception as exc:
            output.say(f"Summarization failed: {exc}")
            return
        runtime.sessions.set_summary(session.id, summary, estimate_tokens(summary))
        output.say(f"Summary updated ({estimate_tokens(summary)} tokens).")

    if not runtime.commands.submit(work):
        bot.reply("Command queue is busy; try again.")


@_command("reset_sandbox", ";;reset_sandbox", "reset this channel's sandbox")
def _cmd_reset_sandbox(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    del args
    if not (trigger.owner or trigger.admin):
        bot.reply("Only the bot owner or an admin can reset the sandbox.")
        return
    channel = str(trigger.sender)
    output = ChannelOutput(bot, channel, runtime.send_lock)

    def work() -> None:
        existed = runtime.sandboxes.reset(channel)
        output.say("Sandbox reset." if existed else "No sandbox was running in this channel.")

    if not runtime.commands.submit(work):
        bot.reply("Command queue is busy; try again.")


@_command("stop", ";;stop", "cancel the running turn")
def _cmd_stop(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    del args
    session = runtime.session_manager.ensure_active(_identity(trigger, runtime))
    if runtime.runners.stop(session.id):
        bot.say("Stopping the current turn.")
    else:
        bot.say("Nothing is running in this session.")


@_command("status", ";;status", "turn or context status")
def _cmd_status(
    bot: SopelWrapper,
    trigger: Trigger,
    runtime: PluginRuntime,
    args: str,
) -> None:
    del args
    session = runtime.session_manager.ensure_active(_identity(trigger, runtime))
    snapshot = runtime.runners.snapshot(session.id)
    if snapshot is not None and snapshot.running is not None:
        running = snapshot.running
        elapsed = max(0, int(time.monotonic() - running.started_at))
        tool = f" -> {running.tool}" if running.tool else ""
        bot.say(
            f"turn {running.turn_id[:8]} · {running.nick} · {running.model} · "
            f"{running.node}{tool} · {elapsed}s · {snapshot.queued} queued · "
            ";;stop to cancel"
        )
        return

    model = session.model or runtime.settings.default_model or "no model"
    info = runtime.catalog.cached_model(model)
    used = session.context_tokens
    if info is not None and info.context_length:
        limit = resolve_context_length(runtime.settings, info)
        percent = used * 100 // limit if limit else 0
        bot.say(
            f"{model} · context {used}/{limit} ({percent}%) · "
            f"summary {session.summary_tokens} · {session.name}"
        )
    else:
        bot.say(
            f"{model} · context {used} tokens · summary {session.summary_tokens} · {session.name}"
        )


@plugin.rule(r"^;\s+(.+)$")
@plugin.require_chanmsg
@plugin.rate(user=2)
def handle_prompt(bot: SopelWrapper, trigger: Trigger) -> None:
    """Send a prompt to the active session."""
    runtime = get_runtime(bot)
    identity = _identity(trigger, runtime)
    if runtime.settings.allowed_nicks:
        allowed = {normalize_nick(nick) for nick in runtime.settings.allowed_nicks}
        if identity.nick not in allowed:
            bot.reply("You are not allowed to use this bot.")
            return

    session = runtime.session_manager.ensure_active(
        identity, model=runtime.settings.default_model or None
    )
    model = session.model or runtime.settings.default_model
    if not model:
        bot.reply("No model selected; use ;;use_model or set default_model.")
        return

    request = TurnRequest(
        session_id=session.id,
        network=identity.network,
        channel=str(trigger.sender),
        nick=identity.nick,
        text=(trigger.group(1) or "").strip(),
        model=model,
        output=ChannelOutput(bot, str(trigger.sender), runtime.send_lock),
    )
    if not runtime.runners.submit(request):
        bot.reply("Session queue is full; wait or use ;;stop.")


@plugin.rule(r"^;;(\S+)(?:\s+(.*))?$")
@plugin.require_chanmsg
@plugin.rate(user=1)
def handle_command(bot: SopelWrapper, trigger: Trigger) -> None:
    """Dispatch ``;;`` commands."""
    runtime = get_runtime(bot)
    name = (trigger.group(1) or "").lower()
    args = (trigger.group(2) or "").strip()
    handler = _COMMANDS.get(name)
    if handler is None:
        bot.reply(f"unknown command {name!r}; try ;;help")
        return

    try:
        handler(bot, trigger, runtime, args)
    except (LookupError, PermissionError, ValueError) as exc:
        bot.reply(str(exc) or "command failed")
    except Exception:
        LOGGER.exception("AI command %s failed", name)
        bot.reply("command failed; details are in the bot log")
