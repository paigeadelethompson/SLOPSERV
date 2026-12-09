"""Ollama model catalog, chat model factory, and context sizing."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.messages import BaseMessage
from langchain_ollama import ChatOllama

from sopel_ai.config import Settings

LOGGER = logging.getLogger(__name__)
FALLBACK_CONTEXT_LENGTH = 8192
DEFAULT_TEMPERATURE = 0.2


class OllamaError(RuntimeError):
    """Base error for Ollama catalog failures."""


class OllamaUnavailableError(OllamaError):
    """Raised when the Ollama server cannot be reached."""


class ModelNotFoundError(OllamaError, LookupError):
    """Raised when a model reference does not match a local model."""


class AmbiguousModelError(OllamaError, LookupError):
    """Raised when a model reference matches more than one local model."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by the model server."""

    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for one locally available Ollama model."""

    name: str
    context_length: int | None = None
    capabilities: tuple[str, ...] = ()
    parameter_size: str = ""
    quantization: str = ""
    family: str = ""
    size_bytes: int = 0

    def supports(self, capability: str) -> bool | None:
        """Return capability support, or None when the server did not say."""
        if not self.capabilities:
            return None
        return capability in self.capabilities

    @property
    def tool_support(self) -> bool | None:
        return self.supports("tools")

    @property
    def thinking_support(self) -> bool | None:
        return self.supports("thinking")

    @property
    def embedding_only(self) -> bool:
        return "embedding" in self.capabilities and "completion" not in self.capabilities


def format_context(tokens: int | None) -> str:
    """Format a context window compactly, for example ``32k``."""
    if not tokens:
        return "?"
    if tokens < 1024:
        return str(tokens)
    value = tokens / 1024
    if value >= 10:
        return f"{value:.0f}k"
    return f"{value:.1f}k".rstrip("0").rstrip(".")


def format_model_line(model: ModelInfo, *, current: bool = False) -> str:
    """Format one model for a channel listing."""
    marker = "*" if current else " "
    capabilities = ",".join(model.capabilities) or "?"
    details = " ".join(part for part in (model.parameter_size, model.quantization) if part)
    line = f"{marker} {model.name} ctx={format_context(model.context_length)}"
    line = f"{line} [{capabilities}]"
    if details:
        line = f"{line} {details}"
    return line


def format_model_table(models: Sequence[ModelInfo], *, current: str | None = None) -> list[str]:
    """Format every model as an aligned IRC-friendly table."""
    if not models:
        return ["No models found."]

    rows: list[tuple[str, str, str, str, str]] = [
        (
            "*" if model.name == current else " ",
            model.name,
            format_context(model.context_length),
            ",".join(model.capabilities) or "?",
            " ".join(part for part in (model.parameter_size, model.quantization) if part),
        )
        for model in models
    ]
    headers = ("", "Model", "Ctx", "Capabilities", "Details")
    widths = [max(len(headers[index]), *(len(row[index]) for row in rows)) for index in range(5)]

    def render(row: tuple[str, str, str, str, str]) -> str:
        return (
            f"{row[0]:<{widths[0]}} {row[1]:<{widths[1]}} "
            f"{row[2]:>{widths[2]}} {row[3]:<{widths[3]}} {row[4]}"
        ).rstrip()

    separator = "-+-".join("-" * width for width in widths)
    return [render(headers), separator, *(render(row) for row in rows)]


def ensure_chat_model(model: ModelInfo) -> str | None:
    """Reject embedding models and warn when tool support is absent.

    Returns a warning string, or None when the model is ready for the harness.
    """
    if model.embedding_only:
        raise ModelNotFoundError(f"{model.name} is an embedding model and cannot be used for chat")
    if model.tool_support is False:
        return (
            f"{model.name} does not advertise tool support; "
            "sandbox and browser tools will be unavailable"
        )
    return None


def extract_context_length(model_info: dict[str, Any], family: str | None = None) -> int | None:
    """Find the model's context length in Ollama's ``model_info`` payload."""
    candidates: list[tuple[str, int]] = []
    for key, value in model_info.items():
        if not isinstance(key, str) or not isinstance(value, int) or value <= 0:
            continue
        if key == "context_length" or key.endswith(".context_length"):
            candidates.append((key, value))
    if not candidates:
        return None
    if family:
        wanted = family.lower()
        for key, value in candidates:
            if key.split(".", 1)[0].lower() == wanted:
                return value
    return max(value for _, value in candidates)


class OllamaModelCatalog:
    """Cached client for Ollama's model listing and detail endpoints."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 10.0,
        ttl: float = 60.0,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._ttl = ttl
        self._clock = clock
        self._client = client or httpx.Client(timeout=timeout)
        self._owns_client = client is None
        self._lock = threading.Lock()
        self._cache: list[ModelInfo] | None = None
        self._cache_at: float | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def invalidate(self) -> None:
        with self._lock:
            self._cache = None
            self._cache_at = None

    def list_models(self, *, force: bool = False) -> list[ModelInfo]:
        """Return all local models, refreshing the cache when stale."""
        with self._lock:
            if (
                not force
                and self._cache is not None
                and self._cache_at is not None
                and self._clock() - self._cache_at < self._ttl
            ):
                return list(self._cache)

        entries = self._fetch_tags()
        workers = min(8, len(entries)) or 1
        with ThreadPoolExecutor(max_workers=workers) as pool:
            models = list(pool.map(self._load_model, entries))

        with self._lock:
            self._cache = models
            self._cache_at = self._clock()
        return list(models)

    def get_model(self, reference: str, *, force: bool = False) -> ModelInfo:
        """Resolve a name, ``name:tag``, or unique prefix."""
        models = self.list_models(force=force)
        return self._resolve_reference(models, reference)

    def cached_model(self, reference: str) -> ModelInfo | None:
        """Resolve against the current cache without touching the network."""
        with self._lock:
            models = list(self._cache) if self._cache is not None else None
        if models is None:
            return None
        try:
            return self._resolve_reference(models, reference)
        except (ModelNotFoundError, AmbiguousModelError):
            return None

    @staticmethod
    def _resolve_reference(models: list[ModelInfo], reference: str) -> ModelInfo:
        clean = reference.strip().lower()
        if not clean:
            raise ModelNotFoundError("model name cannot be empty")

        for model in models:
            if model.name.lower() == clean:
                return model
        if ":" not in clean:
            latest = f"{clean}:latest"
            for model in models:
                if model.name.lower() == latest:
                    return model

        matches = [model for model in models if model.name.lower().startswith(clean)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            choices = ", ".join(model.name for model in matches[:8])
            raise AmbiguousModelError(f"model reference is ambiguous: {choices}")
        raise ModelNotFoundError(f"model {reference!r} is not available locally")

    def context_length(self, reference: str) -> int | None:
        return self.get_model(reference).context_length

    def _fetch_tags(self) -> list[dict[str, Any]]:
        payload = self._get_json("/api/tags")
        entries = payload.get("models")
        if not isinstance(entries, list):
            raise OllamaError("Ollama returned no model list")
        return [entry for entry in entries if isinstance(entry, dict)]

    def _load_model(self, entry: dict[str, Any]) -> ModelInfo:
        name = str(entry.get("name") or entry.get("model") or "").strip()
        details = entry.get("details")
        detail_map = details if isinstance(details, dict) else {}
        show: dict[str, Any] = {}
        try:
            show = self._post_json("/api/show", {"model": name})
        except OllamaError as exc:
            LOGGER.warning("Could not inspect Ollama model %s: %s", name, exc)

        show_details = show.get("details")
        if isinstance(show_details, dict):
            detail_map = {**detail_map, **show_details}
        model_info = show.get("model_info")
        info_map = model_info if isinstance(model_info, dict) else {}
        capabilities = show.get("capabilities")
        capability_list = capabilities if isinstance(capabilities, list) else []
        normalized = tuple(
            dict.fromkeys(
                str(capability).lower()
                for capability in capability_list
                if isinstance(capability, str)
            )
        )
        family = str(detail_map.get("family") or "")
        size = entry.get("size")
        return ModelInfo(
            name=name,
            context_length=extract_context_length(info_map, family or None),
            capabilities=normalized,
            parameter_size=str(detail_map.get("parameter_size") or ""),
            quantization=str(detail_map.get("quantization_level") or ""),
            family=family,
            size_bytes=int(size) if isinstance(size, int) else 0,
        )

    def _get_json(self, path: str) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        try:
            response = self._client.get(url, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(f"cannot reach Ollama at {self._base_url}: {exc}") from exc
        return self._parse(response)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        try:
            response = self._client.post(url, json=payload, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(f"cannot reach Ollama at {self._base_url}: {exc}") from exc
        return self._parse(response)

    @staticmethod
    def _parse(response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            raise OllamaError(
                f"Ollama returned HTTP {response.status_code} for {response.request.url}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaError("Ollama returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise OllamaError("Ollama returned an unexpected payload")
        return payload


def resolve_context_length(settings: Settings, model: ModelInfo) -> int:
    """Choose the effective context window for a model."""
    if model.context_length is None:
        return settings.max_context_override or FALLBACK_CONTEXT_LENGTH
    if settings.max_context_override:
        return min(model.context_length, settings.max_context_override)
    return model.context_length


def build_chat_model(
    settings: Settings,
    model: ModelInfo,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatOllama:
    """Build a ChatOllama instance sized for the selected model."""
    kwargs: dict[str, Any] = {
        "model": model.name,
        "base_url": settings.ollama_base_url,
        "num_ctx": resolve_context_length(settings, model),
        "num_predict": settings.context_reserve_tokens,
        "temperature": temperature,
    }
    if model.thinking_support is not None:
        kwargs["reasoning"] = model.thinking_support
    return ChatOllama(**kwargs)


class ChatModelProvider:
    """Recreate the chat model only when the selected model or context changes."""

    def __init__(self, settings: Settings, catalog: OllamaModelCatalog) -> None:
        self._settings = settings
        self._catalog = catalog
        self._lock = threading.Lock()
        self._model: ChatOllama | None = None
        self._key: tuple[str, int, bool | None] | None = None

    def get(self, reference: str) -> ChatOllama:
        info = self._catalog.get_model(reference)
        context = resolve_context_length(self._settings, info)
        key = (info.name, context, info.thinking_support)
        with self._lock:
            if self._model is None or self._key != key:
                self._model = build_chat_model(self._settings, info)
                self._key = key
            return self._model


def extract_token_usage(message: BaseMessage) -> TokenUsage:
    """Read prompt/completion token counts from a LangChain message."""
    prompt: int | None = None
    completion: int | None = None
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        prompt = usage.get("input_tokens")
        completion = usage.get("output_tokens")
    metadata = message.response_metadata if isinstance(message.response_metadata, dict) else {}
    if not isinstance(prompt, int):
        prompt = metadata.get("prompt_eval_count")
    if not isinstance(completion, int):
        completion = metadata.get("eval_count")

    return TokenUsage(
        prompt_tokens=prompt if isinstance(prompt, int) and prompt >= 0 else 0,
        completion_tokens=(completion if isinstance(completion, int) and completion >= 0 else 0),
    )
