"""Embedding backends for semantic search."""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

DEFAULT_EMBEDDING_MODELS = {
    "model2vec": "minishlab/potion-retrieval-32M",
    "ollama": "nomic-embed-text",
}


class OllamaEmbedder(Embeddings):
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


class Model2VecEmbedder(Embeddings):
    """Local static embeddings via model2vec, loaded on first use."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from model2vec import StaticModel

                self._model = StaticModel.from_pretrained(self._model_name)
            return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(list(texts), normalize=True)
        return [list(map(float, vector)) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._load().encode(text, normalize=True)
        return list(map(float, vector))


def make_embedder(
    backend: str,
    model: str = "",
    *,
    base_url: str = "",
    timeout: float = 60.0,
) -> Embeddings | None:
    """Build the configured embedding backend, or None when disabled."""
    if backend == "none":
        return None
    if backend not in DEFAULT_EMBEDDING_MODELS:
        raise ValueError(f"unknown embedding backend: {backend}")
    name = model or DEFAULT_EMBEDDING_MODELS[backend]
    if backend == "model2vec":
        return Model2VecEmbedder(name)
    return OllamaEmbedder(name, base_url, timeout=timeout)
