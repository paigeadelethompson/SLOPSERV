"""Parent-side sandbox process lifecycle and request protocol."""

from __future__ import annotations

import multiprocessing
import queue
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from sopel_ai.sandbox.child import child_main


@dataclass(frozen=True)
class SandboxResult:
    """Result of one sandboxed execution."""

    ok: bool
    stdout: str = ""
    stderr: str = ""
    result: str = ""
    error: str = ""
    timed_out: bool = False


class SandboxManager:
    """Own one persistent RestrictedPython process for a channel."""

    def __init__(
        self,
        *,
        channel: str,
        timeout: float = 30.0,
        memory_mb: int = 512,
        cpu_seconds: int = 30,
        max_output: int = 6000,
        on_outbound: Callable[[dict[str, Any]], None] | None = None,
        on_tool: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self.channel = channel
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.cpu_seconds = cpu_seconds
        self.max_output = max_output
        self._on_outbound = on_outbound
        self._on_tool = on_tool
        self._context = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._process: Any = None
        self._inbound: Any = None
        self._outbound: Any = None
        self._dispatcher: threading.Thread | None = None
        self._pending: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._last_used = time.monotonic()

    @property
    def last_used(self) -> float:
        return self._last_used

    def execute(
        self,
        code: str,
        *,
        timeout: float | None = None,
        session_id: str | None = None,
    ) -> SandboxResult:
        """Execute code in the persistent namespace."""
        wait = self.timeout if timeout is None else timeout
        self._last_used = time.monotonic()
        with self._lock:
            self._ensure_started()
            request_id = uuid4().hex
            waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[request_id] = waiter
            self._inbound.put(
                {
                    "id": request_id,
                    "op": "exec",
                    "code": code,
                    "session_id": session_id,
                }
            )
            try:
                response = waiter.get(timeout=wait)
            except queue.Empty:
                self._terminate()
                return SandboxResult(
                    ok=False,
                    error=f"execution exceeded {wait:g}s; sandbox was reset",
                    timed_out=True,
                )
            finally:
                self._pending.pop(request_id, None)
            return SandboxResult(
                ok=bool(response.get("ok")),
                stdout=str(response.get("stdout", "")),
                stderr=str(response.get("stderr", "")),
                result=str(response.get("result", "")),
                error=str(response.get("error", "")),
            )

    def reset(self) -> None:
        """Discard the namespace and background state."""
        with self._lock:
            self._terminate()

    def send_event(self, event: str, payload: Any = None) -> bool:
        """Deliver an event to registered sandbox hooks."""
        self._last_used = time.monotonic()
        with self._lock:
            if self._process is None or self._inbound is None:
                return False
            if not self._process.is_alive():
                return False
            self._inbound.put({"op": "event", "event": event, "payload": payload})
            return True

    def close(self) -> None:
        """Stop the child process."""
        with self._lock:
            process = self._process
            if process is not None and self._inbound is not None:
                with suppress(Exception):
                    self._inbound.put({"op": "shutdown"})
            self._terminate()

    def _ensure_started(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        self._terminate()
        self._inbound = self._context.Queue()
        self._outbound = self._context.Queue()
        self._process = self._context.Process(
            target=child_main,
            args=(
                self._inbound,
                self._outbound,
                self.memory_mb,
                self.cpu_seconds,
                self.max_output,
            ),
            name=f"sandbox-{self.channel}",
            daemon=True,
        )
        self._process.start()
        self._dispatcher = threading.Thread(
            target=self._dispatch,
            name=f"sandbox-dispatch-{self.channel}",
            daemon=True,
        )
        self._dispatcher.start()

    def _dispatch(self) -> None:
        outbound = self._outbound
        while outbound is not None:
            try:
                message = outbound.get(timeout=0.2)
            except queue.Empty:
                process = self._process
                if process is None or not process.is_alive():
                    return
                continue
            if isinstance(message, dict) and message.get("kind") == "tool_request":
                self._handle_tool(message)
                continue
            if not isinstance(message, dict) or message.get("kind") != "result":
                if (
                    isinstance(message, dict)
                    and message.get("kind") == "outbound"
                    and self._on_outbound is not None
                ):
                    with suppress(Exception):
                        self._on_outbound(message)
                continue
            waiter = self._pending.get(str(message.get("id")))
            if waiter is not None:
                waiter.put(message)

    def _handle_tool(self, message: dict[str, Any]) -> None:
        inbound = self._inbound
        if inbound is None:
            return
        request_id = str(message.get("request_id") or "")
        name = str(message.get("name") or "")
        arguments = message.get("arguments")
        args = arguments if isinstance(arguments, dict) else {}
        if self._on_tool is None:
            inbound.put(
                {
                    "op": "tool_result",
                    "id": request_id,
                    "ok": False,
                    "error": "no tool handler is configured",
                }
            )
            return
        try:
            result = self._on_tool(name, args)
        except Exception as exc:
            inbound.put(
                {
                    "op": "tool_result",
                    "id": request_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return
        inbound.put(
            {
                "op": "tool_result",
                "id": request_id,
                "ok": True,
                "result": str(result),
            }
        )

    def _terminate(self) -> None:
        process = self._process
        self._process = None
        self._inbound = None
        self._outbound = None
        if process is not None:
            process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
        dispatcher = self._dispatcher
        self._dispatcher = None
        if dispatcher is not None:
            dispatcher.join(timeout=1)
