"""Streaming helpers for reasoning and tool status output."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from sopel_ai.rendering.irc import IrcStyle
from sopel_ai.rendering.markdown import render_plain, render_reasoning


@dataclass
class ReasoningBuffer:
    """Coalesce streamed reasoning into throttled gray IRC lines."""

    max_bytes: int = 400
    color: int = 14
    prefix: str = "∴ "
    flush_interval: float = 1.5
    max_lines: int = 20
    _clock: Callable[[], float] = field(default=time.monotonic)
    _pending: str = ""
    _last_flush: float | None = None
    _lines_sent: int = 0
    _exhausted: bool = False

    def add(self, text: str, *, now: float | None = None) -> list[str]:
        """Add streamed text, returning lines when the flush interval elapsed."""
        if self._exhausted:
            return []
        self._pending += text
        current = self._clock() if now is None else now
        if self._last_flush is not None and current - self._last_flush < self.flush_interval:
            return []
        return self.flush(now=current)

    def flush(self, *, now: float | None = None, force: bool = False) -> list[str]:
        """Flush pending reasoning, respecting the throttle unless forced."""
        if self._exhausted:
            return []
        current = self._clock() if now is None else now
        if (
            not force
            and self._last_flush is not None
            and current - self._last_flush < self.flush_interval
        ):
            return []

        pending = self._pending.strip("\n")
        self._pending = ""
        self._last_flush = current
        if not pending.strip():
            return []

        remaining = self.max_lines - self._lines_sent
        if remaining <= 0:
            self._exhausted = True
            return []

        lines = render_reasoning(
            pending,
            max_bytes=self.max_bytes,
            color=self.color,
            prefix=self.prefix,
        )
        if len(lines) > remaining:
            lines = lines[:remaining]
            self._exhausted = True
        self._lines_sent += len(lines)
        if self._lines_sent >= self.max_lines:
            self._exhausted = True
        return lines

    def reset(self) -> None:
        """Reset for a new turn."""
        self._pending = ""
        self._last_flush = None
        self._lines_sent = 0
        self._exhausted = False


def render_tool_breadcrumb(
    name: str,
    detail: str = "",
    *,
    max_bytes: int = 400,
    color: int = 14,
) -> list[str]:
    """Render a subdued tool-status line."""
    label = f"⚙ {name}"
    if detail:
        label = f"{label}({detail})"
    return render_plain(label, max_bytes=max_bytes, style=IrcStyle(fg=color))
