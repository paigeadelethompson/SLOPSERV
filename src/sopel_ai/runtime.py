"""Per-bot runtime state shared by Sopel rules and workers."""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.engine import Engine

from sopel_ai.browser.worker import BrowserConfig, BrowserPool
from sopel_ai.config import Settings
from sopel_ai.db.repositories import (
    MessageRepository,
    SandboxRunRepository,
    SessionRepository,
)
from sopel_ai.harness.checkpointer import SopelCheckpointSaver
from sopel_ai.harness.embeddings import make_embedder
from sopel_ai.harness.executor import AgentExecutor
from sopel_ai.harness.graph import GraphDependencies, build_graph
from sopel_ai.harness.models import ChatModelProvider, OllamaModelCatalog
from sopel_ai.harness.runner import RunnerPool
from sopel_ai.harness.state import AgentState
from sopel_ai.harness.tools.browser import make_browser_tools
from sopel_ai.harness.tools.registry import ToolRegistry
from sopel_ai.harness.tools.sandbox import make_sandbox_tools
from sopel_ai.sandbox.pool import SandboxPool
from sopel_ai.sessions.manager import SessionManager

_RUNTIME_KEY = "sopel_ai_runtime"


class ChannelOutput:
    """Serialize IRC sends from worker threads."""

    def __init__(self, bot: Any, channel: str, lock: threading.Lock) -> None:
        self._bot = bot
        self._channel = channel
        self._lock = lock

    def say(self, text: str) -> None:
        with self._lock:
            self._bot.say(text, self._channel)

    def notice(self, text: str) -> None:
        with self._lock:
            self._bot.notice(text, self._channel)


class SlidingWindowLimiter:
    """A small per-key sliding-window rate limiter."""

    def __init__(
        self,
        limit: int = 10,
        window: float = 10.0,
        clock: Any = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and now - events[0] >= self._window:
                events.popleft()
            if len(events) >= self._limit:
                return False
            events.append(now)
            return True


class CommandExecutor:
    """Run slow command work off Sopel's dispatch thread."""

    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sopel-ai-cmd")
        self._closed = False

    def submit(self, work: Any) -> bool:
        if self._closed:
            return False
        try:
            self._pool.submit(work)
        except RuntimeError:
            return False
        return True

    def close(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)


@dataclass
class PluginRuntime:
    """Long-lived objects owned by one Sopel bot instance."""

    network: str
    settings: Settings
    engine: Engine
    sessions: SessionRepository
    messages: MessageRepository
    sandbox_runs: SandboxRunRepository
    session_manager: SessionManager
    catalog: OllamaModelCatalog
    models: ChatModelProvider
    tools: ToolRegistry
    checkpointer: SopelCheckpointSaver
    graph: CompiledStateGraph[AgentState, Any, AgentState, AgentState]
    executor: AgentExecutor
    runners: RunnerPool
    commands: CommandExecutor
    sandboxes: SandboxPool
    browsers: BrowserPool
    sandbox_limiter: SlidingWindowLimiter = field(default_factory=SlidingWindowLimiter)
    send_lock: threading.Lock = field(default_factory=threading.Lock)

    def close(self) -> None:
        """Release resources owned by the runtime."""
        self.runners.close()
        self.commands.close()
        self.sandboxes.close()
        self.browsers.close()
        self.catalog.close()


def build_runtime(*, network: str, settings: Settings, engine: Engine) -> PluginRuntime:
    """Construct the runtime for a bot."""
    sessions = SessionRepository(engine)
    messages = MessageRepository(engine)
    catalog = OllamaModelCatalog(
        settings.ollama_base_url,
        timeout=float(settings.request_timeout),
    )
    models = ChatModelProvider(settings, catalog)
    sandboxes = SandboxPool(
        timeout=float(settings.sandbox_timeout),
        memory_mb=settings.sandbox_memory_mb,
        cpu_seconds=settings.sandbox_timeout,
        max_output=settings.tool_output_max_chars,
        max_processes=settings.sandbox_max_processes,
        idle_timeout=float(settings.sandbox_idle_timeout),
    )
    tools = ToolRegistry(make_sandbox_tools(sandboxes))
    embedder = (
        make_embedder(
            settings.embedding_backend,
            settings.embedding_model,
            base_url=settings.ollama_base_url,
            timeout=float(settings.request_timeout),
        )
        if settings.browser_enabled
        else None
    )
    browsers = BrowserPool(
        BrowserConfig(
            engine=settings.browser_engine,
            headless=settings.browser_headless,
            timeout=float(settings.browser_timeout),
            max_sessions=settings.browser_max_sessions,
            idle_timeout=float(settings.browser_idle_timeout),
            binary_path=settings.browser_binary,
            driver_path=settings.browser_driver,
            block_private=settings.browser_block_private,
        ),
        max_chars=settings.tool_output_max_chars,
        embedder=embedder,
    )
    if settings.browser_enabled:
        for browser_tool in make_browser_tools(browsers):
            tools.register(browser_tool)
    checkpointer = SopelCheckpointSaver(engine)
    graph = build_graph(
        GraphDependencies(
            settings=settings,
            models=models,
            sessions=sessions,
            tools=tools.all(),
        ),
        checkpointer,
    )
    executor = AgentExecutor(
        graph,
        settings=settings,
        models=models,
        catalog=catalog,
        sessions=sessions,
        messages=messages,
        tools=tools.all(),
    )
    return PluginRuntime(
        network=network,
        settings=settings,
        engine=engine,
        sessions=sessions,
        messages=messages,
        sandbox_runs=SandboxRunRepository(engine),
        session_manager=SessionManager(sessions),
        catalog=catalog,
        models=models,
        tools=tools,
        checkpointer=checkpointer,
        graph=graph,
        executor=executor,
        runners=RunnerPool(executor, max_queue=settings.turn_queue_depth),
        commands=CommandExecutor(),
        sandboxes=sandboxes,
        browsers=browsers,
    )


def set_runtime(bot: Any, runtime: PluginRuntime) -> None:
    """Attach a runtime to a Sopel bot."""
    bot.memory[_RUNTIME_KEY] = runtime


def get_runtime(bot: Any) -> PluginRuntime:
    """Return the attached runtime or fail clearly."""
    runtime = bot.memory.get(_RUNTIME_KEY)
    if not isinstance(runtime, PluginRuntime):
        raise RuntimeError("AI plugin runtime is not initialized")
    return runtime


def pop_runtime(bot: Any) -> PluginRuntime | None:
    """Detach and return the runtime, if any."""
    runtime = bot.memory.pop(_RUNTIME_KEY, None)
    return runtime if isinstance(runtime, PluginRuntime) else None
