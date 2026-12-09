"""Semantic index over text from opened browser pages."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class SearchHit:
    """One matching chunk of page text."""

    url: str
    title: str
    text: str
    score: float


def chunk_text(
    text: str,
    *,
    size: int = _CHUNK_SIZE,
    overlap: int = _CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping windows, preferring paragraph breaks."""
    if size <= 0:
        raise ValueError("size must be positive")
    clean = text.strip()
    if not clean:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=max(0, min(overlap, size - 1)),
    )
    return splitter.split_text(clean)


class PageIndex:
    """Thread-safe page chunks backed by LangChain's in-memory vector store."""

    def __init__(self, embedder: Embeddings) -> None:
        self._embedder = embedder
        self._lock = threading.Lock()
        self._store = InMemoryVectorStore(embedding=embedder)

    def add_page(self, url: str, title: str, text: str) -> int:
        """Chunk and embed a page; returns the number of chunks stored."""
        chunks = chunk_text(text)
        if not chunks:
            return 0
        documents = [
            Document(page_content=chunk, metadata={"url": url, "title": title}) for chunk in chunks
        ]
        with self._lock:
            self._store.add_documents(documents)
        return len(documents)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Return the closest chunks by cosine similarity."""
        with self._lock:
            results = self._store.similarity_search_with_score(query, k=max(1, k))
        return [
            SearchHit(
                url=str(document.metadata.get("url", "")),
                title=str(document.metadata.get("title", "")),
                text=document.page_content,
                score=float(score),
            )
            for document, score in results
        ]

    def clear(self) -> None:
        """Drop every stored chunk."""
        with self._lock:
            self._store = InMemoryVectorStore(embedding=self._embedder)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store.store)
