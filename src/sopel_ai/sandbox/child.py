"""Sandbox child process: persistent namespace, tasks, and event hooks."""

from __future__ import annotations

import ast
import contextlib
import contextvars
import io
import queue
import re
import resource
import sys
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any
from uuid import uuid4

from sopel_ai.sandbox.policy import build_namespace, compile_sandboxed

_CURRENT_SESSION: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "sandbox_session", default=None
)


def install_limits(memory_mb: int, cpu_seconds: int) -> None:
    """Apply best-effort process resource limits."""
    limits = [
        (resource.RLIMIT_AS, memory_mb * 1024 * 1024),
        (resource.RLIMIT_CPU, cpu_seconds),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 64),
    ]
    for which, value in limits:
        try:
            resource.setrlimit(which, (value, value))
        except (OSError, ValueError):
            continue


def install_audit_hook() -> None:
    """Block dangerous operations even if the policy is bypassed."""

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            mode = args[1] if len(args) > 1 else None
            if isinstance(mode, str) and any(flag in mode for flag in "wax+"):
                raise RuntimeError("file writes are not allowed in the sandbox")
            return
        if event.startswith("socket.") or event in {
            "subprocess.Popen",
            "os.system",
            "os.exec",
            "ctypes.dlopen",
        }:
            raise RuntimeError(f"{event} is not allowed in the sandbox")

    sys.addaudithook(audit)


@dataclass(frozen=True)
class _Hook:
    handler: Callable[..., Any]
    context: contextvars.Context
    channel: str | None = None
    pattern: re.Pattern[str] | None = None


class SandboxRuntime:
    """Shared state for one sandbox process."""

    def __init__(self, outbound: Any, max_output: int) -> None:
        self.outbound = outbound
        self.max_output = max_output
        self.namespace = build_namespace()
        self._hooks: dict[str, list[_Hook]] = {}
        self._tool_waiters: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._tasks: set[threading.Thread] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.namespace["bot"] = SandboxBotApi(self)
        self.namespace["on"] = self.on
        self.namespace["off"] = self.off
        self.namespace["spawn"] = self.spawn
        self.namespace["every"] = self.every
        self.namespace["after"] = self.after

    def emit(self, message: dict[str, Any]) -> None:
        message.setdefault("kind", "outbound")
        session_id = _CURRENT_SESSION.get()
        if session_id is not None:
            message.setdefault("session_id", session_id)
        self.outbound.put(message)

    def on(
        self,
        event: str,
        handler: Callable[..., Any] | None = None,
        *,
        channel: str | None = None,
        pattern: str | None = None,
    ) -> Any:
        if handler is None:

            def register(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.on(event, fn, channel=channel, pattern=pattern)
                return fn

            return register
        compiled = re.compile(pattern) if pattern else None
        with self._lock:
            self._hooks.setdefault(event, []).append(
                _Hook(
                    handler=handler,
                    context=contextvars.copy_context(),
                    channel=channel,
                    pattern=compiled,
                )
            )
        return handler

    def off(self, event: str, handler: Callable[..., Any] | None = None) -> None:
        with self._lock:
            if handler is None:
                self._hooks.pop(event, None)
                return
            hooks = self._hooks.get(event, [])
            self._hooks[event] = [hook for hook in hooks if hook.handler is not handler]

    def register_tool_waiter(self, request_id: str) -> queue.Queue[dict[str, Any]]:
        waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            self._tool_waiters[request_id] = waiter
        return waiter

    def resolve_tool_result(self, message: dict[str, Any]) -> None:
        with self._lock:
            waiter = self._tool_waiters.pop(str(message.get("id")), None)
        if waiter is not None:
            waiter.put(message)

    def dispatch(self, event: str, payload: Any) -> None:
        with self._lock:
            hooks = list(self._hooks.get(event, ())) + list(self._hooks.get("*", ()))
        payload_channel = payload.get("channel") if isinstance(payload, dict) else None
        rendered = str(payload)
        for hook in hooks:
            if hook.channel is not None and payload_channel != hook.channel:
                continue
            if hook.pattern is not None and not hook.pattern.search(rendered):
                continue
            self._start(partial(self._run_hook, hook, event, payload))

    @staticmethod
    def _run_hook(hook: _Hook, event: str, payload: Any) -> None:
        hook.context.run(hook.handler, event, payload)

    def spawn(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        context = contextvars.copy_context()
        self._start(lambda: context.run(function, *args, **kwargs))

    def every(self, seconds: float, function: Callable[..., Any], *args: Any) -> None:
        context = contextvars.copy_context()
        delay = max(0.05, float(seconds))

        def loop() -> None:
            while not self._stop.wait(delay):
                context.run(function, *args)

        self._start(loop)

    def after(self, seconds: float, function: Callable[..., Any], *args: Any) -> None:
        context = contextvars.copy_context()
        delay = max(0.0, float(seconds))

        def run_once() -> None:
            if not self._stop.wait(delay):
                context.run(function, *args)

        self._start(run_once)

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            tasks = list(self._tasks)
        for task in tasks:
            task.join(timeout=0.2)

    def _start(self, target: Callable[[], Any]) -> None:
        def wrapped() -> None:
            try:
                target()
            except BaseException as exc:  # background failures must not kill the process
                self.emit(
                    {
                        "action": "log",
                        "level": "error",
                        "text": f"background task failed: {type(exc).__name__}: {exc}",
                    }
                )
            finally:
                with self._lock:
                    self._tasks.discard(threading.current_thread())

        thread = threading.Thread(target=wrapped, daemon=True)
        with self._lock:
            self._tasks.add(thread)
        thread.start()


class SandboxBotApi:
    """The ``bot`` object exposed to sandboxed code."""

    def __init__(self, runtime: SandboxRuntime) -> None:
        self._runtime = runtime

    def say(self, text: Any) -> None:
        self._runtime.emit({"action": "say", "text": str(text)})

    def me(self, text: Any) -> None:
        self._runtime.emit({"action": "me", "text": str(text)})

    def notice(self, text: Any) -> None:
        self._runtime.emit({"action": "notice", "text": str(text)})

    def prompt(self, text: Any) -> None:
        self._runtime.emit({"action": "prompt", "text": str(text)})

    def emit(self, event: str, payload: Any = None) -> None:
        self._runtime.emit({"action": "emit", "event": str(event), "payload": payload})

    def tool(self, name: str, **kwargs: Any) -> Any:
        request_id = uuid4().hex
        waiter = self._runtime.register_tool_waiter(request_id)
        self._runtime.emit(
            {
                "action": "tool_request",
                "kind": "tool_request",
                "request_id": request_id,
                "name": str(name),
                "arguments": kwargs,
            }
        )
        response = waiter.get()
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error") or "tool call failed"))
        return response.get("result")


def _prepare(source: str) -> Any:
    tree = ast.parse(source)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        expression = tree.body[-1].value
        tree.body[-1] = ast.Assign(
            targets=[ast.Name(id="sandbox_result_value", ctx=ast.Store())],
            value=expression,
        )
        ast.fix_missing_locations(tree)
    return compile_sandboxed(ast.unparse(tree))


def execute(source: str, runtime: SandboxRuntime) -> dict[str, Any]:
    """Run source in the persistent namespace and capture output."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    result: Any = None
    error = ""
    ok = True
    try:
        code = _prepare(source)
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(code, runtime.namespace)
        result = runtime.namespace.pop("sandbox_result_value", None)
    except BaseException as exc:  # keep the supervisor alive
        ok = False
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc(file=stderr)

    return {
        "ok": ok,
        "stdout": stdout.getvalue()[: runtime.max_output],
        "stderr": stderr.getvalue()[: runtime.max_output],
        "result": "" if result is None else repr(result)[: runtime.max_output],
        "error": error[: runtime.max_output],
    }


def child_main(
    inbound: Any,
    outbound: Any,
    memory_mb: int,
    cpu_seconds: int,
    max_output: int,
) -> None:
    """Supervisor loop for one sandbox process."""
    install_limits(memory_mb, cpu_seconds)
    install_audit_hook()
    runtime = SandboxRuntime(outbound, max_output)
    exec_lock = threading.Lock()

    def run_exec(message: dict[str, Any]) -> None:
        with exec_lock:
            token = _CURRENT_SESSION.set(message.get("session_id"))
            try:
                response = execute(str(message.get("code", "")), runtime)
            finally:
                _CURRENT_SESSION.reset(token)
            outbound.put({"id": message.get("id"), "kind": "result", **response})

    while True:
        message = inbound.get()
        operation = message.get("op")
        if operation == "shutdown":
            runtime.stop()
            return
        if operation == "event":
            runtime.dispatch(str(message.get("event", "")), message.get("payload"))
            continue
        if operation == "tool_result":
            runtime.resolve_tool_result(message)
            continue
        if operation == "exec":
            threading.Thread(
                target=run_exec,
                args=(message,),
                daemon=True,
            ).start()
