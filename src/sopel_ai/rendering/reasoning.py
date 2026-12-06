"""Streaming helpers for reasoning and tool status output."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from sopel_ai.rendering.irc import IrcStyle
from sopel_ai.rendering.markdown import render_plain, render_reasoning


@dataclass
class ReasoningBuffer:
    """Coalesce streamed reasoning into throttled, word-safe IRC lines."""

    color: int = 14
    prefix: str = "∴ "
    line_length: int | None = None
    flush_interval: float = 1.5
    max_lines: int = 20
    max_pending_chars: int = 200
    max_hold_seconds: float = 3.0
    _clock: Callable[[], float] = field(default=time.monotonic)
    _pending: str = ""
    _pending_since: float | None = None
    _last_flush: float | None = None
    _lines_sent: int = 0
    _exhausted: bool = False
    _block_started: bool = False

    def add(self, text: str, *, now: float | None = None) -> list[str]:
        """Add streamed text, returning lines when the flush interval elapsed."""
        if self._exhausted:
            return []
        if not self._pending:
            self._pending_since = self._clock() if now is None else now
        self._pending += text
        current = self._clock() if now is None else now
        if self._last_flush is not None and current - self._last_flush < self.flush_interval:
            return []
        return self.flush(now=current)

    def flush(self, *, now: float | None = None, force: bool = False) -> list[str]:
        """Flush a word-safe prefix, or everything when forced."""
        if self._exhausted:
            return []
        current = self._clock() if now is None else now
        if (
            not force
            and self._last_flush is not None
            and current - self._last_flush < self.flush_interval
        ):
            return []
        self._last_flush = current

        pending = self._pending
        if not pending.strip():
            self._pending = ""
            if force:
                self._block_started = False
            return []

        if force:
            emit = pending
            self._pending = ""
            self._pending_since = None
        else:
            complete, separator, remainder = pending.rpartition("\n")
            if separator:
                emit = complete
                self._pending = remainder
                self._pending_since = current if remainder else None
            else:
                since = self._pending_since if self._pending_since is not None else current
                age = current - since
                if len(pending) < self.max_pending_chars and age < self.max_hold_seconds:
                    return []
                emit = pending
                self._pending = ""
                self._pending_since = None

        if not self._block_started:
            emit = emit.lstrip()
        emit = emit.rstrip()
        if not emit:
            return []

        label = self.prefix if self.prefix.endswith(" ") else f"{self.prefix} "
        if self._block_started:
            label = " " * len(label)
        remaining = self.max_lines - self._lines_sent
        if remaining <= 0:
            self._exhausted = True
            return []
        lines = render_reasoning(
            emit,
            line_length=self.line_length,
            color=self.color,
            prefix=label,
        )
        if len(lines) > remaining:
            lines = lines[:remaining]
            self._exhausted = True
        self._lines_sent += len(lines)
        if self._lines_sent >= self.max_lines:
            self._exhausted = True
        self._block_started = True
        if force:
            self._block_started = False
        return lines

    def reset(self) -> None:
        """Reset for a new turn."""
        self._pending = ""
        self._pending_since = None
        self._last_flush = None
        self._lines_sent = 0
        self._exhausted = False
        self._block_started = False


def render_tool_breadcrumb(
    name: str,
    detail: str = "",
    *,
    line_length: int | None = None,
    color: int = 14,
) -> list[str]:
    """Render a subdued tool-status line."""
    label = f"⚙ {name}"
    if detail:
        label = f"{label}({detail})"
    return render_plain(label, line_length=line_length, style=IrcStyle(fg=color))
