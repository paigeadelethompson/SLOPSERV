"""Selenium browser workers and per-session pool."""

from __future__ import annotations

import queue
import re
import socket
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlparse

from langchain_core.embeddings import Embeddings

from sopel_ai.browser.index import PageIndex


@dataclass(frozen=True)
class BrowserConfig:
    engine: str = "firefox"
    headless: bool = True
    timeout: float = 30.0
    max_sessions: int = 2
    idle_timeout: float = 900.0
    binary_path: str = ""
    driver_path: str = ""
    block_private: bool = False


def validate_url(url: str, *, block_private: bool = False) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("browser URLs must be absolute http(s) URLs")
    if block_private:
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            addresses = {
                info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            }
        except OSError as exc:
            raise ValueError(f"cannot resolve browser host {host!r}: {exc}") from exc
        for address in addresses:
            parsed_address = ip_address(address)
            if (
                parsed_address.is_private
                or parsed_address.is_loopback
                or parsed_address.is_link_local
                or parsed_address.is_reserved
                or parsed_address.is_unspecified
            ):
                raise ValueError(f"browser host {host!r} resolves to a private address")
    return url.strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n...[truncated]"


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_FIREFOX_PREFS: dict[str, str | int | bool] = {
    "app.update.auto": False,
    "app.update.enabled": False,
    "browser.shell.checkDefaultBrowser": False,
    "browser.startup.page": 0,
    "datareporting.policy.dataSubmissionEnabled": False,
    "network.captive-portal-service.enabled": False,
    "network.connectivity-service.enabled": False,
    "toolkit.telemetry.enabled": False,
}


def _create_driver(config: BrowserConfig) -> Any:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.chrome.service import Service as ChromeService
    from selenium.webdriver.firefox.options import Options as FirefoxOptions
    from selenium.webdriver.firefox.service import Service as FirefoxService

    if config.engine == "firefox":
        firefox_options = FirefoxOptions()
        if config.headless:
            firefox_options.add_argument("-headless")
        if config.binary_path:
            firefox_options.binary_location = config.binary_path
        firefox_options.page_load_strategy = "eager"
        for key, value in _FIREFOX_PREFS.items():
            firefox_options.set_preference(key, value)
        firefox_service = (
            FirefoxService(executable_path=config.driver_path)
            if config.driver_path
            else FirefoxService()
        )
        driver: Any = webdriver.Firefox(options=firefox_options, service=firefox_service)
    else:
        chrome_options = ChromeOptions()
        if config.headless:
            chrome_options.add_argument("--headless=new")
        if config.binary_path:
            chrome_options.binary_location = config.binary_path
        chrome_options.page_load_strategy = "eager"
        chrome_service = (
            ChromeService(executable_path=config.driver_path)
            if config.driver_path
            else ChromeService()
        )
        driver = webdriver.Chrome(options=chrome_options, service=chrome_service)
    driver.set_page_load_timeout(config.timeout)
    return driver


class BrowserWorker:
    """One Selenium driver driven by a serialized command queue."""

    def __init__(
        self,
        config: BrowserConfig,
        *,
        driver_factory: Callable[[BrowserConfig], Any] = _create_driver,
        max_chars: int = 6000,
        embedder: Embeddings | None = None,
    ) -> None:
        self._config = config
        self._factory = driver_factory
        self._max_chars = max_chars
        self._driver: Any = None
        self.index = PageIndex(embedder) if embedder is not None else None
        self._queue: queue.Queue[tuple[str, tuple[Any, ...], Future[Any]] | None] = queue.Queue()
        self._closed = False
        self._last_used = time.monotonic()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    @property
    def last_used(self) -> float:
        return self._last_used

    def submit(self, command: str, *args: Any) -> Future[Any]:
        if self._closed:
            raise RuntimeError("browser worker is closed")
        future: Future[Any] = Future()
        self._queue.put((command, args, future))
        return future

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=5)
        driver, self._driver = self._driver, None
        if driver is not None:
            with suppress(Exception):
                driver.quit()

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            command, args, future = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                self._last_used = time.monotonic()
                method = getattr(self, f"_cmd_{command}")
                future.set_result(method(*args))
            except BaseException as exc:  # report to the caller, keep worker alive
                future.set_exception(exc)

    def _driver_or_start(self) -> Any:
        if self._driver is None:
            self._driver = self._factory(self._config)
        return self._driver

    def _snapshot(self, selector: str = "") -> str:
        driver = self._driver_or_start()
        if selector:
            element = driver.find_element("css selector", selector)
            text = element.text
        else:
            element = driver.find_element("tag name", "body")
            text = element.text
        body = _truncate(_clean_text(text), self._max_chars)
        return f"{driver.title}\n{driver.current_url}\n{body}"

    def _navigate(self, action: Callable[[], Any]) -> bool:
        """Run a navigation, keeping the loaded DOM when the page stalls."""
        from selenium.common.exceptions import TimeoutException

        driver = self._driver_or_start()
        try:
            action()
        except TimeoutException:
            with suppress(Exception):
                driver.execute_script("window.stop()")
            return False
        return True

    def _cmd_open(self, url: str) -> str:
        driver = self._driver_or_start()
        validated = validate_url(url, block_private=self._config.block_private)
        complete = self._navigate(lambda: driver.get(validated))
        snapshot = self._snapshot()
        if not complete:
            return f"Page load timed out; showing partial content.\n{snapshot}"
        return snapshot

    def _cmd_text(self, selector: str = "") -> str:
        return self._snapshot(selector)

    def _cmd_source(self) -> str:
        driver = self._driver_or_start()
        element = driver.find_element("tag name", "body")
        return f"{driver.title}\n{driver.current_url}\n{element.text}"

    def _cmd_click(self, selector: str) -> str:
        driver = self._driver_or_start()
        element = driver.find_element("css selector", selector)
        complete = self._navigate(element.click)
        suffix = "" if complete else " (page load timed out)"
        return f"Clicked {selector}; now at {driver.current_url}{suffix}"

    def _cmd_type(self, selector: str, text: str, submit: bool = False) -> str:
        driver = self._driver_or_start()
        element = driver.find_element("css selector", selector)
        element.clear()
        element.send_keys(text)
        if submit:
            from selenium.webdriver.common.keys import Keys

            element.send_keys(Keys.ENTER)
            return f"Submitted {selector}; now at {driver.current_url}"
        return f"Typed into {selector}"

    def _cmd_wait_for(self, selector: str) -> str:
        driver = self._driver_or_start()
        deadline = time.monotonic() + self._config.timeout
        while time.monotonic() < deadline:
            try:
                driver.find_element("css selector", selector)
            except Exception:
                time.sleep(0.25)
                continue
            return f"Element {selector} is present"
        raise TimeoutError(f"element {selector!r} did not appear in time")

    def _cmd_back(self) -> str:
        driver = self._driver_or_start()
        complete = self._navigate(driver.back)
        snapshot = self._snapshot()
        if not complete:
            return f"Page load timed out; showing partial content.\n{snapshot}"
        return snapshot


class BrowserPool:
    """Own browser workers per session with eviction and idle reaping."""

    def __init__(
        self,
        config: BrowserConfig,
        *,
        driver_factory: Callable[[BrowserConfig], Any] = _create_driver,
        max_chars: int = 6000,
        clock: Callable[[], float] = time.monotonic,
        embedder: Embeddings | None = None,
    ) -> None:
        self._config = config
        self._factory = driver_factory
        self._max_chars = max_chars
        self._clock = clock
        self._embedder = embedder
        self._lock = threading.Lock()
        self._workers: dict[str, BrowserWorker] = {}

    @property
    def search_enabled(self) -> bool:
        """Whether a page index is available for semantic search."""
        return self._embedder is not None

    @property
    def command_timeout(self) -> float:
        """Wall-clock budget for one queued browser command."""
        return max(60.0, self._config.timeout + 30.0)

    def sessions(self) -> list[str]:
        with self._lock:
            return list(self._workers)

    def get(self, session_id: str) -> BrowserWorker:
        to_close: list[BrowserWorker] = []
        with self._lock:
            self._reap_locked(to_close)
            worker = self._workers.get(session_id)
            if worker is None:
                if len(self._workers) >= max(1, self._config.max_sessions):
                    oldest = min(
                        self._workers,
                        key=lambda key: self._workers[key].last_used,
                    )
                    to_close.append(self._workers.pop(oldest))
                worker = BrowserWorker(
                    self._config,
                    driver_factory=self._factory,
                    max_chars=self._max_chars,
                    embedder=self._embedder,
                )
                self._workers[session_id] = worker
        for item in to_close:
            item.close()
        return worker

    def existing(self, session_id: str) -> BrowserWorker | None:
        """Return the worker for a session without creating one."""
        with self._lock:
            return self._workers.get(session_id)

    def close_session(self, session_id: str) -> bool:
        with self._lock:
            worker = self._workers.pop(session_id, None)
        if worker is None:
            return False
        worker.close()
        return True

    def reap_idle(self) -> int:
        expired: list[BrowserWorker] = []
        with self._lock:
            self._reap_locked(expired)
        for worker in expired:
            worker.close()
        return len(expired)

    def close(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.close()

    def _reap_locked(self, sink: list[BrowserWorker]) -> None:
        if self._config.idle_timeout <= 0:
            return
        now = self._clock()
        expired = [
            key
            for key, worker in self._workers.items()
            if now - worker.last_used >= self._config.idle_timeout
        ]
        for key in expired:
            sink.append(self._workers.pop(key))
