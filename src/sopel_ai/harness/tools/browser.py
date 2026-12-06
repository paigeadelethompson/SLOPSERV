"""Browser tools exposed to the model."""

from __future__ import annotations

import time

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, ToolException, tool

from sopel_ai.browser.worker import BrowserPool
from sopel_ai.harness.embeddings import Embedder

_SEARCH_RESULT_LIMIT = 20


def make_browser_tools(
    pool: BrowserPool,
    embedder: Embedder | None = None,
) -> list[BaseTool]:
    """Build Selenium browser tools bound to the per-session pool."""

    def worker(config: RunnableConfig) -> tuple[str, str]:
        configurable = config.get("configurable", {})
        return (
            str(configurable.get("thread_id", "")),
            str(configurable.get("channel", "")),
        )

    def run(config: RunnableConfig, command: str, *args: object) -> str:
        session_id, _channel = worker(config)
        if not session_id:
            raise ToolException("browser error: no session context")
        future = pool.get(session_id).submit(command, *args)
        while not future.running() and not future.done():
            time.sleep(0.05)
        try:
            return str(future.result(pool.command_timeout))
        except TimeoutError as exc:
            if not future.done():
                pool.close_session(session_id)
                raise ToolException(
                    f"browser {command} timed out after {pool.command_timeout:.0f}s"
                ) from exc
            raise ToolException(f"browser {command} failed: {exc}") from exc
        except Exception as exc:
            raise ToolException(f"browser {command} failed: {type(exc).__name__}: {exc}") from exc

    def index_page(config: RunnableConfig, url: str) -> int:
        """Index the full text of the page the browser is showing."""
        session_id, _channel = worker(config)
        try:
            source = run(config, "source")
        except ToolException:
            return 0
        title, _, rest = source.partition("\n")
        page_url, _, body = rest.partition("\n")
        return pool.get(session_id).index.add_page(page_url or url, title, body)

    @tool
    def browser_open(url: str, config: RunnableConfig) -> str:
        """Open an http(s) URL and return the page title, URL, and text."""
        result = run(config, "open", url)
        if embedder is not None:
            chunks = index_page(config, url)
            if chunks:
                result += (
                    f"\n[{chunks} text chunks indexed; use browser_search to search the full page]"
                )
        return result

    @tool
    def browser_search(query: str, config: RunnableConfig, k: int = 5) -> str:
        """Semantically search the text of pages opened in this session."""
        session_id, _channel = worker(config)
        if not session_id:
            raise ToolException("browser error: no session context")
        if embedder is None:
            raise ToolException("semantic search is not configured")
        index = pool.get(session_id).index
        try:
            index.ensure_embedded(embedder)
            vector = embedder.embed_query(query)
        except Exception as exc:
            raise ToolException(f"embedding failed: {type(exc).__name__}: {exc}") from exc
        limit = max(1, min(int(k), _SEARCH_RESULT_LIMIT))
        hits = index.search(vector, limit)
        if not hits:
            return "No pages indexed yet; open a page with browser_open first."
        return "\n\n".join(f"{hit.title} ({hit.url}) [{hit.score:.2f}]\n{hit.text}" for hit in hits)

    @tool
    def browser_text(selector: str, config: RunnableConfig) -> str:
        """Return page text, or the text of one CSS selector."""
        return run(config, "text", selector)

    @tool
    def browser_click(selector: str, config: RunnableConfig) -> str:
        """Click the first element matching a CSS selector."""
        return run(config, "click", selector)

    @tool
    def browser_type(selector: str, text: str, config: RunnableConfig) -> str:
        """Clear and type into a CSS-selected input."""
        return run(config, "type", selector, text, False)

    @tool
    def browser_wait_for(selector: str, config: RunnableConfig) -> str:
        """Wait for a CSS-selected element to appear."""
        return run(config, "wait_for", selector)

    @tool
    def browser_back(config: RunnableConfig) -> str:
        """Go back in the browser history."""
        return run(config, "back")

    @tool
    def browser_close(config: RunnableConfig) -> str:
        """Close the browser for this session."""
        session_id, _channel = worker(config)
        if not session_id:
            raise ToolException("browser error: no session context")
        return "Browser closed" if pool.close_session(session_id) else "No browser was open"

    tools = [
        browser_open,
        browser_text,
        browser_click,
        browser_type,
        browser_wait_for,
        browser_back,
        browser_close,
    ]
    if embedder is not None:
        tools.insert(1, browser_search)
    return tools
