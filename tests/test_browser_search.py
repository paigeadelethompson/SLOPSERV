"""Semantic browser page index tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.tools import ToolException

from sopel_ai.browser.index import PageIndex, chunk_text
from sopel_ai.browser.worker import BrowserConfig, BrowserPool
from sopel_ai.harness.embeddings import (
    Model2VecEmbedder,
    OllamaEmbedder,
    make_embedder,
)
from sopel_ai.harness.tools.browser import make_browser_tools

_VOCAB = ("cat", "dog", "news", "mat", "sat")


class FakeEmbedder(Embeddings):
    """Deterministic bag-of-words embedder for offline tests."""

    def _vector(self, text: str) -> list[float]:
        words = [word.strip(".,").lower() for word in text.split()]
        return [float(words.count(token)) for token in _VOCAB]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class BrokenDocumentEmbedder(FakeEmbedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding model unavailable")


class BrokenQueryEmbedder(FakeEmbedder):
    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("query embedding unavailable")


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
    index = PageIndex(embedder)
    index.add_page("http://a", "A", "the cat sat on the mat")
    index.add_page("http://b", "B", "the dog read the news")

    hits = index.search("cat", k=1)

    assert hits[0].url == "http://a"
    assert "cat" in hits[0].text


def test_page_index_does_not_duplicate_on_search() -> None:
    embedder = FakeEmbedder()
    index = PageIndex(embedder)
    index.add_page("http://a", "A", "the cat sat")

    first = index.search("cat", k=10)
    second = index.search("cat", k=10)

    assert len(first) == len(second) == 1
    assert len(index) == 1


def test_browser_search_finds_opened_page_text() -> None:
    pool = BrowserPool(
        BrowserConfig(),
        driver_factory=lambda config: TextDriver("the cat sat on the mat"),
        embedder=FakeEmbedder(),
    )
    tools = {tool.name: tool for tool in make_browser_tools(pool)}
    try:
        opened = tools["browser_open"].invoke({"url": "http://example.com"}, config=_config())
        assert "indexed" in opened

        result = tools["browser_search"].invoke({"query": "cat"}, config=_config())
    finally:
        pool.close()

    assert "the cat sat on the mat" in result
    assert "http://example.com" in result


def test_browser_search_without_pages() -> None:
    pool = BrowserPool(
        BrowserConfig(),
        driver_factory=lambda config: TextDriver("nothing here"),
        embedder=FakeEmbedder(),
    )
    tools = {tool.name: tool for tool in make_browser_tools(pool)}
    try:
        result = tools["browser_search"].invoke({"query": "cat"}, config=_config())
    finally:
        pool.close()

    assert "No pages indexed" in result


def test_browser_open_reports_indexing_failure() -> None:
    pool = BrowserPool(
        BrowserConfig(),
        driver_factory=lambda config: TextDriver("the cat sat"),
        embedder=BrokenDocumentEmbedder(),
    )
    tools = {tool.name: tool for tool in make_browser_tools(pool)}
    try:
        opened = tools["browser_open"].invoke({"url": "http://example.com"}, config=_config())
    finally:
        pool.close()

    assert "page indexing failed" in opened
    assert "RuntimeError" in opened


def test_browser_search_reports_query_embedding_failure() -> None:
    pool = BrowserPool(
        BrowserConfig(),
        driver_factory=lambda config: TextDriver("the cat sat"),
        embedder=BrokenQueryEmbedder(),
    )
    tools = {tool.name: tool for tool in make_browser_tools(pool)}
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


def test_make_embedder_selects_backend() -> None:
    assert make_embedder("none") is None
    assert isinstance(make_embedder("model2vec"), Model2VecEmbedder)
    assert isinstance(make_embedder("ollama", base_url="http://host"), OllamaEmbedder)

    with pytest.raises(ValueError):
        make_embedder("bogus")


def test_model2vec_embedder_uses_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import model2vec

    seen: list[tuple[Any, bool]] = []

    class FakeModel:
        def encode(self, sentences: Any, normalize: bool = False) -> Any:
            seen.append((sentences, normalize))
            if isinstance(sentences, list):
                return [[float(len(text)), 1.0] for text in sentences]
            return [float(len(sentences)), 1.0]

    monkeypatch.setattr(
        model2vec.StaticModel,
        "from_pretrained",
        staticmethod(lambda name: FakeModel()),
    )
    embedder = Model2VecEmbedder("fake-model")

    assert seen == []
    assert embedder.embed_documents(["a", "bb"]) == [[1.0, 1.0], [2.0, 1.0]]
    assert embedder.embed_query("ccc") == [3.0, 1.0]
    assert all(normalize for _, normalize in seen)
