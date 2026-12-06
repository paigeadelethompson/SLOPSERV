"""Per-session turn queues and cancellation."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import uuid4

LOGGER = logging.getLogger(__name__)


class OutputSink(Protocol):
    """Destination for messages produced by a turn."""

    def say(self, text: str) -> None:
        """Send one IRC message."""


@dataclass(frozen=True)
class TurnRequest:
    """One prompt to execute for a session."""

    session_id: str
    network: str
    channel: str
    nick: str
    text: str
    model: str
    output: OutputSink
    line_length: int | None = None


class _GuardedOutput:
    """Drop output once a turn has been cancelled or closed."""

    def __init__(self, output: OutputSink, cancel: threading.Event) -> None:
        self._output = output
        self._cancel = cancel

    def say(self, text: str) -> None:
        if not self._cancel.is_set():
            self._output.say(text)


@dataclass
class TurnStatus:
    """Mutable progress information for the running turn."""

    turn_id: str
    nick: str
    model: str
    started_at: float
    node: str = "queued"
    tool: str | None = None
    cancel_requested: bool = False


@dataclass(frozen=True)
class RunnerSnapshot:
    """A point-in-time view of one session runner."""

    running: TurnStatus | None
    queued: int


TurnHandler = Callable[[TurnRequest, threading.Event, TurnStatus], None]


class SessionRunner:
    """A single worker thread and bounded queue for one session."""

    def __init__(
        self,
        session_id: str,
        handler: TurnHandler,
        *,
        max_queue: int = 4,
    ) -> None:
        self.session_id = session_id
        self._handler = handler
        self._queue: queue.Queue[TurnRequest | None] = queue.Queue(maxsize=max_queue)
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._current: TurnStatus | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._work,
            name=f"sopel-ai-{session_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, request: TurnRequest) -> bool:
        with self._lock:
            if self._closed:
                return False
        try:
            self._queue.put_nowait(request)
        except queue.Full:
            return False
        return True

    def stop(self) -> bool:
        """Cancel the running turn and drop queued turns."""
        with self._lock:
            if self._current is None:
                return False
            self._cancel.set()
            self._current.cancel_requested = True

        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                self._queue.put_nowait(None)
                break
        return True

    def snapshot(self) -> RunnerSnapshot:
        with self._lock:
            running = replace(self._current) if self._current is not None else None
        return RunnerSnapshot(running=running, queued=self._queue.qsize())

    def close(self, *, timeout: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cancel.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(None)
        self._thread.join(timeout=timeout)

    def _work(self) -> None:
        while True:
            request = self._queue.get()
            if request is None:
                return

            status = TurnStatus(
                turn_id=uuid4().hex,
                nick=request.nick,
                model=request.model,
                started_at=time.monotonic(),
            )
            with self._lock:
                self._current = status
                self._cancel.clear()
            try:
                guarded = replace(
                    request,
                    output=_GuardedOutput(request.output, self._cancel),
                )
                self._handler(guarded, self._cancel, status)
            except Exception:
                LOGGER.exception("AI turn failed for session %s", self.session_id)
            finally:
                with self._lock:
                    self._current = None


class RunnerPool:
    """Lazily create and track one runner per session."""

    def __init__(
        self,
        handler: TurnHandler,
        *,
        max_queue: int = 4,
        max_runners: int = 64,
    ) -> None:
        self._handler = handler
        self._max_queue = max_queue
        self._max_runners = max_runners
        self._lock = threading.Lock()
        self._runners: dict[str, SessionRunner] = {}

    def submit(self, request: TurnRequest) -> bool:
        runner = self._get_or_create(request.session_id)
        return runner.submit(request) if runner is not None else False

    def snapshot(self, session_id: str) -> RunnerSnapshot | None:
        with self._lock:
            runner = self._runners.get(session_id)
        return runner.snapshot() if runner is not None else None

    def stop(self, session_id: str) -> bool:
        with self._lock:
            runner = self._runners.get(session_id)
        return runner.stop() if runner is not None else False

    def close_session(self, session_id: str) -> None:
        with self._lock:
            runner = self._runners.pop(session_id, None)
        if runner is not None:
            runner.close()

    def close(self) -> None:
        with self._lock:
            runners = list(self._runners.values())
            self._runners.clear()
        for runner in runners:
            runner.close()

    def _get_or_create(self, session_id: str) -> SessionRunner | None:
        with self._lock:
            runner = self._runners.get(session_id)
            if runner is not None:
                return runner
            if len(self._runners) >= self._max_runners:
                return None
            runner = SessionRunner(
                session_id,
                self._handler,
                max_queue=self._max_queue,
            )
            self._runners[session_id] = runner
            return runner
