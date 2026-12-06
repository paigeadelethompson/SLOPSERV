"""Sandbox tools exposed to the model."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from sopel_ai.sandbox.pool import SandboxPool


def make_sandbox_tools(pool: SandboxPool) -> list[BaseTool]:
    """Build sandbox tools bound to the per-channel pool."""

    @tool
    def sandbox_exec(code: str, config: RunnableConfig) -> str:
        """Execute Python in this channel's persistent sandbox.

        The namespace survives between calls. You can define functions,
        register event hooks with on(event, handler), and start background
        work with spawn(fn), every(seconds, fn), or after(seconds, fn).
        Use bot.say(text) to speak in the channel and bot.prompt(text) to
        wake this session later. Return printed output and the last
        expression value.
        """
        configurable = config.get("configurable", {})
        channel = str(configurable.get("channel", ""))
        session_id = configurable.get("thread_id")
        if not channel:
            return "sandbox error: no channel context"
        sandbox = pool.get(channel)
        result = sandbox.execute(
            code,
            session_id=str(session_id) if session_id else None,
        )
        if result.timed_out:
            return f"sandbox timeout: {result.error}"

        parts: list[str] = []
        if result.stdout.strip():
            parts.append(result.stdout.rstrip())
        if result.result:
            parts.append(f"=> {result.result}")
        if result.error:
            parts.append(f"error: {result.error}")
        elif result.stderr.strip():
            parts.append(result.stderr.rstrip())
        return "\n".join(parts) or "(no output)"

    return [sandbox_exec]
