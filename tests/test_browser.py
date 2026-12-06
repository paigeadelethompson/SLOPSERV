"""Browser worker and pool tests with a fake WebDriver."""

from typing import Any

import pytest
from langchain_core.tools import ToolException

from sopel_ai.browser.worker import BrowserConfig, BrowserPool, validate_url
from sopel_ai.harness.tools.browser import make_browser_tools


class FakeElement:
    def __init__(self, text: str) -> None:
        self.text = text
        self.clicked = False
        self.cleared = False
        self.typed: list[str] = []

    def click(self) -> None:
        self.clicked = True

    def clear(self) -> None:
        self.cleared = True

    def send_keys(self, value: str) -> None:
        self.typed.append(value)


class FakeDriver:
    def __init__(self) -> None:
        self.title = "Example"
        self.current_url = "about:blank"
        self.quit_called = False
        self.timeout: float | None = None

    def set_page_load_timeout(self, timeout: float) -> None:
        self.timeout = timeout

    def get(self, url: str) -> None:
        self.current_url = url

    def find_element(self, by: str, selector: str) -> FakeElement:
        if by == "tag name":
            return FakeElement("body text")
        return FakeElement(f"element {selector}")

    def back(self) -> None:
        self.current_url = "http://example.com/back"

    def quit(self) -> None:
        self.quit_called = True


def test_browser_worker_commands() -> None:
    pool = BrowserPool(
        BrowserConfig(max_sessions=1, idle_timeout=0),
        driver_factory=lambda config: FakeDriver(),
    )
    try:
        worker = pool.get("session-1")
        opened = worker.submit("open", "http://example.com/page").result(2)
        assert opened.startswith("Example\nhttp://example.com/page")
        assert "body text" in opened

        assert "body text" in worker.submit("text").result(2)
        assert "Clicked #go" in worker.submit("click", "#go").result(2)
        assert "Typed into #q" in worker.submit("type", "#q", "hello").result(2)
        assert "Element #q" in worker.submit("wait_for", "#q").result(2)
        assert "http://example.com/back" in worker.submit("back").result(2)

        with pytest.raises(ValueError):
            worker.submit("open", "file:///etc/passwd").result(2)
    finally:
        pool.close()


def test_browser_pool_evicts_and_reaps() -> None:
    drivers: list[FakeDriver] = []

    def factory(config: BrowserConfig) -> Any:
        driver = FakeDriver()
        drivers.append(driver)
        return driver

    pool = BrowserPool(
        BrowserConfig(max_sessions=1, idle_timeout=1),
        driver_factory=factory,
        clock=lambda: 10**9,
    )
    try:
        pool.get("session-1").submit("open", "http://example.com").result(2)
        assert len(drivers) == 1
        pool.get("session-2")
        assert drivers[0].quit_called
        assert pool.sessions() == ["session-2"]

        assert pool.reap_idle() == 1
        assert pool.sessions() == []
    finally:
        pool.close()


def test_validate_url_blocks_private_addresses() -> None:
    assert validate_url("http://example.com/path") == "http://example.com/path"
    assert validate_url("http://127.0.0.1") == "http://127.0.0.1"

    with pytest.raises(ValueError):
        validate_url("http://127.0.0.1", block_private=True)
    with pytest.raises(ValueError):
        validate_url("file:///etc/passwd")


def test_browser_tools_are_registered() -> None:
    pool = BrowserPool(BrowserConfig(), driver_factory=lambda config: FakeDriver())
    try:
        names = [tool.name for tool in make_browser_tools(pool)]
    finally:
        pool.close()

    assert names == [
        "browser_open",
        "browser_text",
        "browser_click",
        "browser_type",
        "browser_wait_for",
        "browser_back",
        "browser_close",
    ]


class SlowDriver(FakeDriver):
    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[str] = []

    def get(self, url: str) -> None:
        from selenium.common.exceptions import TimeoutException

        raise TimeoutException("Navigation timed out")

    def execute_script(self, script: str) -> None:
        self.scripts.append(script)


def test_browser_open_recovers_from_page_load_timeout() -> None:
    driver = SlowDriver()
    pool = BrowserPool(BrowserConfig(), driver_factory=lambda config: driver)
    try:
        page = pool.get("session-1").submit("open", "http://example.com").result(5)
    finally:
        pool.close()

    assert "partial content" in page
    assert "Example" in page
    assert "body text" in page
    assert driver.scripts == ["window.stop()"]


def test_browser_tool_failure_raises_tool_exception() -> None:
    def broken(config: BrowserConfig) -> Any:
        raise RuntimeError("no driver available")

    pool = BrowserPool(BrowserConfig(), driver_factory=broken)
    tools = {tool.name: tool for tool in make_browser_tools(pool)}
    try:
        with pytest.raises(ToolException, match="browser open failed"):
            tools["browser_open"].invoke(
                {"url": "http://example.com"},
                config={"configurable": {"thread_id": "session-1"}},
            )
    finally:
        pool.close()


def test_browser_tool_without_session_raises() -> None:
    pool = BrowserPool(BrowserConfig(), driver_factory=lambda config: FakeDriver())
    tools = {tool.name: tool for tool in make_browser_tools(pool)}
    try:
        with pytest.raises(ToolException, match="no session context"):
            tools["browser_open"].invoke({"url": "http://example.com"})
    finally:
        pool.close()
