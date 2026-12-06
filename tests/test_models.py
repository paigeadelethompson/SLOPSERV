"""Ollama catalog, model factory, and reasoning extraction tests."""

import json
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage

from sopel_ai.config import Settings
from sopel_ai.harness.models import (
    AmbiguousModelError,
    ChatModelProvider,
    ModelInfo,
    ModelNotFoundError,
    OllamaModelCatalog,
    OllamaUnavailableError,
    TokenUsage,
    build_chat_model,
    ensure_chat_model,
    extract_context_length,
    extract_token_usage,
    format_context,
    format_model_line,
    format_model_table,
)
from sopel_ai.harness.reasoning import split_reasoning

TAGS: dict[str, Any] = {
    "models": [
        {
            "name": "llama3.2:latest",
            "model": "llama3.2:latest",
            "size": 123,
            "details": {
                "family": "llama",
                "parameter_size": "3.2B",
                "quantization_level": "Q4_K_M",
            },
        },
        {
            "name": "qwen2.5:7b",
            "model": "qwen2.5:7b",
            "details": {"family": "qwen2"},
        },
        {
            "name": "qwen2.5:14b",
            "model": "qwen2.5:14b",
            "details": {"family": "qwen2"},
        },
        {
            "name": "nomic-embed-text:latest",
            "model": "nomic-embed-text:latest",
            "details": {"family": "nomic-bert"},
        },
    ]
}

SHOW: dict[str, dict[str, Any]] = {
    "llama3.2:latest": {
        "model_info": {"llama.context_length": 131072},
        "capabilities": ["completion", "tools", "thinking"],
    },
    "qwen2.5:7b": {
        "model_info": {"qwen2.context_length": 32768},
        "capabilities": ["completion", "tools"],
    },
    "qwen2.5:14b": {
        "model_info": {"qwen2.context_length": 32768},
        "capabilities": ["completion"],
    },
    "nomic-embed-text:latest": {
        "model_info": {"nomic-bert.context_length": 8192},
        "capabilities": ["embedding"],
    },
}


def make_client(
    calls: list[tuple[str, str]],
    *,
    failing_show: set[str] | None = None,
    connection_error: bool = False,
) -> httpx.Client:
    failing = failing_show or set()

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if connection_error:
            raise httpx.ConnectError("boom", request=request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        if request.url.path == "/api/show":
            payload = json.loads(request.content)
            name = payload["model"]
            if name in failing:
                return httpx.Response(500)
            return httpx.Response(200, json=SHOW[name])
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_catalog_lists_models_with_details() -> None:
    calls: list[tuple[str, str]] = []
    catalog = OllamaModelCatalog("http://ollama", client=make_client(calls))

    models = catalog.list_models()
    by_name = {model.name: model for model in models}

    assert len(models) == 4
    llama = by_name["llama3.2:latest"]
    assert llama.context_length == 131072
    assert llama.capabilities == ("completion", "tools", "thinking")
    assert llama.tool_support is True
    assert llama.thinking_support is True
    assert llama.parameter_size == "3.2B"
    assert llama.quantization == "Q4_K_M"
    assert format_context(llama.context_length) == "128k"
    assert "ctx=128k" in format_model_line(llama, current=True)
    assert format_model_line(llama, current=True).startswith("*")

    embedding = by_name["nomic-embed-text:latest"]
    assert embedding.embedding_only is True
    assert embedding.tool_support is False


def test_catalog_cache_and_ttl() -> None:
    calls: list[tuple[str, str]] = []
    now = [0.0]
    catalog = OllamaModelCatalog(
        "http://ollama",
        client=make_client(calls),
        ttl=60,
        clock=lambda: now[0],
    )

    catalog.list_models()
    first_tags = sum(1 for _, path in calls if path == "/api/tags")
    first_show = sum(1 for _, path in calls if path == "/api/show")
    catalog.list_models()
    assert sum(1 for _, path in calls if path == "/api/tags") == first_tags
    assert sum(1 for _, path in calls if path == "/api/show") == first_show

    now[0] = 61.0
    catalog.list_models()
    assert sum(1 for _, path in calls if path == "/api/tags") == first_tags + 1
    assert sum(1 for _, path in calls if path == "/api/show") == first_show * 2


def test_catalog_tolerates_show_failure() -> None:
    calls: list[tuple[str, str]] = []
    catalog = OllamaModelCatalog(
        "http://ollama",
        client=make_client(calls, failing_show={"qwen2.5:14b"}),
    )

    models = {model.name: model for model in catalog.list_models()}

    assert models["qwen2.5:14b"].context_length is None
    assert models["qwen2.5:14b"].capabilities == ()
    assert models["qwen2.5:7b"].context_length == 32768


def test_catalog_connection_error() -> None:
    catalog = OllamaModelCatalog("http://ollama", client=make_client([], connection_error=True))
    with pytest.raises(OllamaUnavailableError):
        catalog.list_models()


def test_catalog_model_resolution() -> None:
    catalog = OllamaModelCatalog("http://ollama", client=make_client([]))

    assert catalog.get_model("llama3.2").name == "llama3.2:latest"
    assert catalog.get_model("qwen2.5:7b").name == "qwen2.5:7b"

    with pytest.raises(AmbiguousModelError):
        catalog.get_model("qwen2.5")
    with pytest.raises(ModelNotFoundError):
        catalog.get_model("missing")
    with pytest.raises(ModelNotFoundError):
        catalog.get_model("  ")


def test_format_model_table_lists_all_rows() -> None:
    models = [
        ModelInfo(
            f"model-{index}:latest",
            context_length=8192,
            capabilities=("completion", "tools"),
            parameter_size="7B",
            quantization="Q4_K_M",
        )
        for index in range(30)
    ]

    lines = format_model_table(models, current="model-3:latest")
    text = "\n".join(lines)

    assert len(lines) == 32
    assert any(line.startswith("* model-3:latest") for line in lines)
    assert all(f"model-{index}:latest" in text for index in range(30))
    assert "more" not in text


def test_extract_context_length_prefers_family() -> None:
    info = {"llama.context_length": 4096, "vision.context_length": 8192}

    assert extract_context_length(info, "llama") == 4096
    assert extract_context_length(info) == 8192
    assert extract_context_length({}) is None


def test_ensure_chat_model_rejects_embeddings_and_warns_tools() -> None:
    with pytest.raises(ModelNotFoundError):
        ensure_chat_model(ModelInfo("embed", capabilities=("embedding",)))

    warning = ensure_chat_model(ModelInfo("chat", capabilities=("completion",)))
    assert warning is not None
    assert "tool support" in warning

    ready = ModelInfo("chat", capabilities=("completion", "tools"))
    assert ensure_chat_model(ready) is None


def test_extract_token_usage() -> None:
    from_metadata = AIMessage(
        content="x",
        response_metadata={"prompt_eval_count": 10, "eval_count": 3},
    )
    assert extract_token_usage(from_metadata) == TokenUsage(10, 3)

    from_usage = AIMessage(
        content="x",
        usage_metadata={
            "input_tokens": 5,
            "output_tokens": 2,
            "total_tokens": 7,
        },
    )
    assert extract_token_usage(from_usage) == TokenUsage(5, 2)
    assert extract_token_usage(AIMessage(content="x")) == TokenUsage()


def test_build_chat_model_uses_model_context() -> None:
    settings = Settings()
    model = ModelInfo(
        "test:latest",
        context_length=32768,
        capabilities=("completion", "tools", "thinking"),
    )

    chat = build_chat_model(settings, model)

    assert chat.model == "test:latest"
    assert chat.num_ctx == 32768
    assert chat.num_predict == settings.context_reserve_tokens
    assert chat.reasoning is True
    assert str(chat.base_url).rstrip("/") == settings.ollama_base_url


def test_build_chat_model_respects_override_and_unknown_context() -> None:
    settings = Settings(max_context_override=8192)
    known = ModelInfo("known", context_length=32768)
    unknown = ModelInfo("unknown", context_length=None)

    assert build_chat_model(settings, known).num_ctx == 8192
    assert build_chat_model(settings, unknown).num_ctx == 8192

    no_override = Settings()
    assert build_chat_model(no_override, unknown).num_ctx == 8192


class FakeCatalog:
    def __init__(self) -> None:
        self.models = {
            "a": ModelInfo("a", context_length=4096),
            "b": ModelInfo("b", context_length=4096),
        }

    def get_model(self, reference: str) -> ModelInfo:
        return self.models[reference]


def test_chat_model_provider_recreates_on_model_change() -> None:
    provider = ChatModelProvider(Settings(), FakeCatalog())  # type: ignore[arg-type]

    first = provider.get("a")
    assert provider.get("a") is first

    second = provider.get("b")
    assert second is not first


def test_reasoning_from_content_blocks() -> None:
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "answer"},
        ]
    )

    split = split_reasoning(message)

    assert split.reasoning == "hmm"
    assert split.visible == "answer"
    assert split.has_reasoning


def test_reasoning_chunks_keep_leading_space() -> None:
    message = AIMessage(content="", additional_kwargs={"reasoning_content": " user said hi"})

    split = split_reasoning(message)

    assert split.reasoning == " user said hi"


def test_reasoning_from_metadata() -> None:
    message = AIMessage(content="answer", additional_kwargs={"reasoning_content": "hmm"})

    split = split_reasoning(message)

    assert split.reasoning == "hmm"
    assert split.visible == "answer"


def test_reasoning_from_inline_tags() -> None:
    message = AIMessage(content="<think>hmm</think>answer")

    split = split_reasoning(message)

    assert split.reasoning == "hmm"
    assert split.visible == "answer"


def test_reasoning_blocks_win_over_metadata() -> None:
    message = AIMessage(
        content=[{"type": "thinking", "thinking": "block"}],
        additional_kwargs={"reasoning_content": "metadata"},
    )

    split = split_reasoning(message)

    assert split.reasoning == "block"


def test_no_reasoning() -> None:
    split = split_reasoning(AIMessage(content="plain answer"))

    assert split.reasoning == ""
    assert split.visible == "plain answer"
    assert not split.has_reasoning
