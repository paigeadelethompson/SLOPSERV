"""Per-channel sandbox process pool."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from functools import partial
from typing import Any

from sopel_ai.sandbox.manager import SandboxManager

OutboundHandler = Callable[[str, dict[str, Any]], None]


class SandboxPool:
    """Own one sandbox per channel with idle reaping and a process cap."""

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        memory_mb: int = 512,
        cpu_seconds: int = 30,
        max_output: int = 6000,
        max_processes: int = 4,
        idle_timeout: float = 1800.0,
        on_outbound: OutboundHandler | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._timeout = timeout
        self._memory_mb = memory_mb
        self._cpu_seconds = cpu_seconds
        self._max_output = max_output
        self._max_processes = max(1, max_processes)
        self._idle_timeout = idle_timeout
        self._on_outbound = on_outbound
        self._clock = clock
        self._lock = threading.Lock()
        self._sandboxes: dict[str, SandboxManager] = {}

    def set_outbound_handler(self, handler: OutboundHandler | None) -> None:
        with self._lock:
            self._on_outbound = handler

    def channels(self) -> list[str]:
        with self._lock:
            return list(self._sandboxes)

    def get(self, channel: str) -> SandboxManager:
        """Return the channel's sandbox, creating or evicting as needed."""
        with self._lock:
            self._reap_locked()
            sandbox = self._sandboxes.get(channel)
            if sandbox is not None:
                return sandbox
            if len(self._sandboxes) >= self._max_processes:
                oldest = min(
                    self._sandboxes,
                    key=lambda name: self._sandboxes[name].last_used,
                )
                self._sandboxes.pop(oldest).close()
            sandbox = SandboxManager(
                channel=channel,
                timeout=self._timeout,
                memory_mb=self._memory_mb,
                cpu_seconds=self._cpu_seconds,
                max_output=self._max_output,
                on_outbound=partial(self._outbound, channel),
            )
            self._sandboxes[channel] = sandbox
            return sandbox

    def reset(self, channel: str) -> bool:
        """Reset a channel's sandbox, if one exists."""
        with self._lock:
            sandbox = self._sandboxes.get(channel)
        if sandbox is None:
            return False
        sandbox.reset()
        return True

    def reap_idle(self) -> int:
        """Close sandboxes that have been idle past the timeout."""
        with self._lock:
            return self._reap_locked()

    def close(self) -> None:
        with self._lock:
            sandboxes = list(self._sandboxes.values())
            self._sandboxes.clear()
        for sandbox in sandboxes:
            sandbox.close()

    def _reap_locked(self) -> int:
        if self._idle_timeout <= 0:
            return 0
        now = self._clock()
        expired = [
            channel
            for channel, sandbox in self._sandboxes.items()
            if now - sandbox.last_used >= self._idle_timeout
        ]
        for channel in expired:
            self._sandboxes.pop(channel).close()
        return len(expired)

    def _outbound(self, channel: str, message: dict[str, Any]) -> None:
        with self._lock:
            handler = self._on_outbound
        if handler is not None:
            handler(channel, message)
