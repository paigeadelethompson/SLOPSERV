"""In-memory semantic index over text from opened browser pages."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

from sopel_ai.harness.embeddings import Embedder

_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 200


@dataclass(frozen=True)
class SearchHit:
    """One matching chunk of page text."""

    url: str
    title: str
    text: str
    score: float


@dataclass
class _Chunk:
    url: str
    title: str
    text: str
    vector: list[float] | None = None


def chunk_text(
    text: str,
    *,
    size: int = _CHUNK_SIZE,
    overlap: int = _CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping windows, preferring paragraph breaks."""
    clean = text.strip()
    if not clean:
        return []
    if size <= 0:
        raise ValueError("size must be positive")
    overlap = max(0, min(overlap, size - 1))
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + size, len(clean))
        if end < len(clean):
            window = clean[start:end]
            split = window.rfind("\n\n")
            if split < size // 2:
                split = window.rfind("\n")
            if split < size // 2:
                split = window.rfind(" ")
            if split > 0:
                end = start + split + 1
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=False))


def _norm(vector: list[float]) -> float:
    return math.sqrt(_dot(vector, vector))


class PageIndex:
    """Thread-safe page chunks with lazy embedding and cosine search."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embed_lock = threading.Lock()
        self._pending: list[_Chunk] = []
        self._chunks: list[_Chunk] = []

    def add_page(self, url: str, title: str, text: str) -> int:
        """Queue a page's text for embedding; returns the chunk count."""
        chunks = chunk_text(text)
        with self._lock:
            self._pending.extend(_Chunk(url, title, chunk) for chunk in chunks)
        return len(chunks)

    def ensure_embedded(self, embedder: Embedder) -> None:
        """Embed queued chunks, if any."""
        with self._embed_lock:
            with self._lock:
                pending = self._pending
                self._pending = []
            if not pending:
                return
            vectors = embedder.embed_documents([chunk.text for chunk in pending])
            for chunk, vector in zip(pending, vectors, strict=True):
                chunk.vector = vector
            with self._lock:
                self._chunks.extend(pending)

    def search(self, vector: list[float], k: int = 5) -> list[SearchHit]:
        """Return the closest chunks by cosine similarity."""
        with self._lock:
            chunks = [chunk for chunk in self._chunks if chunk.vector is not None]
        target = _norm(vector)
        if not chunks or target == 0.0:
            return []
        hits: list[SearchHit] = []
        for chunk in chunks:
            assert chunk.vector is not None
            denominator = target * _norm(chunk.vector)
            score = _dot(vector, chunk.vector) / denominator if denominator else 0.0
            hits.append(SearchHit(chunk.url, chunk.title, chunk.text, score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[: max(1, k)]

    def clear(self) -> None:
        """Drop all pending and embedded chunks."""
        with self._lock:
            self._pending.clear()
            self._chunks.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._chunks) + len(self._pending)
