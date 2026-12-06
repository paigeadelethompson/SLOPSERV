"""Sandbox pool and tool construction tests."""

from sopel_ai.harness.tools.sandbox import make_sandbox_tools
from sopel_ai.sandbox.pool import SandboxPool


def test_pool_reuses_and_evicts() -> None:
    pool = SandboxPool(max_processes=1)
    try:
        first = pool.get("#a")
        assert pool.get("#a") is first
        second = pool.get("#b")
        assert second is not first
        assert pool.channels() == ["#b"]
    finally:
        pool.close()


def test_pool_reaps_idle_sandboxes() -> None:
    pool = SandboxPool(idle_timeout=1, clock=lambda: 10**9)
    try:
        pool.get("#a")
        assert pool.reap_idle() == 1
        assert pool.channels() == []
    finally:
        pool.close()


def test_sandbox_tool_is_registered() -> None:
    pool = SandboxPool()
    try:
        tools = make_sandbox_tools(pool)
        assert [tool.name for tool in tools] == ["sandbox_exec"]
    finally:
        pool.close()
