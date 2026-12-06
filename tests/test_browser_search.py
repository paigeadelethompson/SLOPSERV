"""Semantic browser page index tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.tools import ToolException

from sopel_ai.browser.index import PageIndex, chunk_text
from sopel_ai.browser.worker import BrowserConfig, BrowserPool
from sopel_ai.harness.tools.browser import make_browser_tools

_VOCAB = ("cat", "dog", "news", "mat", "sat")


class FakeEmbedder:
    """Deterministic bag-of-words embedder for offline tests."""

    def _vector(self, text: str) -> list[float]:
        words = [word.strip(".,").lower() for word in text.split()]
        return [float(words.count(token)) for token in _VOCAB]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class BrokenEmbedder(FakeEmbedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding model unavailable")


class TextDriver:
    def __init__(self, text: str) -> None:
        self.title = "Page"
        self.current_url = "http://example.com/page"
        self.timeout: float | None = None
        self.quit_called = False
        self._text = text

    def set_page_load_timeout(self, timeout: float) -> None:
        self.timeout = timeout

    def get(self, url: str) -> None:
        self.current_url = url

    def find_element(self, by: str, selector: str) -> Any:
        return SimpleNamespace(text=self._text)

    def back(self) -> None:
        self.current_url = "http://example.com/back"

    def quit(self) -> None:
        self.quit_called = True


def _config(session: str = "session-1") -> dict[str, Any]:
    return {"configurable": {"thread_id": session}}


def test_chunk_text_splits_with_overlap() -> None:
    text = "\n\n".join(f"paragraph {i} " + "x" * 300 for i in range(10))

    chunks = chunk_text(text, size=500, overlap=100)

    assert len(chunks) > 1
    assert chunks[0].startswith("paragraph 0")
    assert chunks[-1].endswith("x")
    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_page_index_ranks_relevant_chunk() -> None:
    embedder = FakeEmbedder()
    index = PageIndex()
    index.add_page("http://a", "A", "the cat sat on the mat")
    index.add_page("http://b", "B", "the dog read the news")
    index.ensure_embedded(embedder)

    hits = index.search(embedder.embed_query("cat"), k=1)

    assert hits[0].url == "http://a"
    assert "cat" in hits[0].text


def test_page_index_embeds_once() -> None:
    embedder = FakeEmbedder()
    index = PageIndex()
    index.add_page("http://a", "A", "the cat sat")
    index.ensure_embedded(embedder)

    before = index.search(embedder.embed_query("cat"), k=10)
    index.ensure_embedded(embedder)
    after = index.search(embedder.embed_query("cat"), k=10)

    assert len(before) == len(after) == 1


def test_browser_search_finds_opened_page_text() -> None:
    pool = BrowserPool(
        BrowserConfig(),
        driver_factory=lambda config: TextDriver("the cat sat on the mat"),
    )
    tools = {tool.name: tool for tool in make_browser_tools(pool, FakeEmbedder())}
    try:
        opened = tools["browser_open"].invoke({"url": "http://example.com"}, config=_config())
        assert "indexed" in opened

        result = tools["browser_search"].invoke({"query": "cat"}, config=_config())
    finally:
        pool.close()

    assert "the cat sat on the mat" in result
    assert "http://example.com" in result


def test_browser_search_without_pages() -> None:
    pool = BrowserPool(BrowserConfig(), driver_factory=lambda config: TextDriver("nothing here"))
    tools = {tool.name: tool for tool in make_browser_tools(pool, FakeEmbedder())}
    try:
        result = tools["browser_search"].invoke({"query": "cat"}, config=_config())
    finally:
        pool.close()

    assert "No pages indexed" in result


def test_browser_search_reports_embedding_failure() -> None:
    pool = BrowserPool(BrowserConfig(), driver_factory=lambda config: TextDriver("the cat sat"))
    tools = {tool.name: tool for tool in make_browser_tools(pool, BrokenEmbedder())}
    try:
        tools["browser_open"].invoke({"url": "http://example.com"}, config=_config())
        with pytest.raises(ToolException, match="embedding failed"):
            tools["browser_search"].invoke({"query": "cat"}, config=_config())
    finally:
        pool.close()


def test_search_tool_absent_without_embedder() -> None:
    pool = BrowserPool(BrowserConfig(), driver_factory=lambda config: TextDriver("x"))
    try:
        names = [tool.name for tool in make_browser_tools(pool)]
    finally:
        pool.close()

    assert "browser_search" not in names
