"""Embedding backends for semantic search."""

from __future__ import annotations

from typing import Protocol

from langchain_ollama import OllamaEmbeddings


class Embedder(Protocol):
    """Minimal embedding interface used by the page index."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""


class OllamaEmbedder:
    """Ollama-backed embedder with a bounded request timeout."""

    def __init__(self, model: str, base_url: str, *, timeout: float = 60.0) -> None:
        self._client = OllamaEmbeddings(
            model=model,
            base_url=base_url,
            client_kwargs={"timeout": timeout},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)
