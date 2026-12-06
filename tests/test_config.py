"""Configuration tests."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from sopel_ai.config import Settings, load_settings


def test_defaults() -> None:
    settings = Settings()
    assert settings.provider == "ollama"
    assert settings.prompt_prefix == ";"
    assert settings.command_prefix == ";;"
    assert settings.browser_engine == "firefox"
    assert settings.show_reasoning is True


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOPEL_AI_OLLAMA_BASE_URL", "http://env.example:11434/")
    monkeypatch.setenv("SOPEL_AI_SHOW_REASONING", "false")

    settings = Settings()

    assert settings.ollama_base_url == "http://env.example:11434"
    assert settings.show_reasoning is False


def test_section_values_are_loaded() -> None:
    section = SimpleNamespace(default_model="section-model", reasoning_color=7)

    settings = load_settings(section)

    assert settings.default_model == "section-model"
    assert settings.reasoning_color == 7


def test_environment_wins_over_section(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOPEL_AI_DEFAULT_MODEL", "env-model")
    section = SimpleNamespace(default_model="section-model")

    settings = load_settings(section)

    assert settings.default_model == "env-model"


@pytest.mark.parametrize(
    ("prompt_prefix", "command_prefix"),
    [(";", ";"), ("", ";;"), (";", " ")],
)
def test_invalid_prefixes(prompt_prefix: str, command_prefix: str) -> None:
    with pytest.raises(ValidationError):
        Settings(prompt_prefix=prompt_prefix, command_prefix=command_prefix)


@pytest.mark.parametrize(
    "overrides",
    [
        {"ollama_base_url": "localhost:11434"},
        {"reasoning_color": 16},
        {"auto_summary_threshold": 1.0},
        {"browser_engine": "safari"},
        {"summary_keep_messages": 0},
        {"max_context_override": -1},
    ],
)
def test_invalid_settings(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings(**overrides)  # type: ignore[arg-type]


def test_context_reserve_allows_unlimited() -> None:
    assert Settings(context_reserve_tokens=-1).context_reserve_tokens == -1
    with pytest.raises(ValidationError):
        Settings(context_reserve_tokens=-2)


def test_allowed_nicks_are_cleaned() -> None:
    settings = Settings(allowed_nicks=[" alice ", "", "bob"])
    assert settings.allowed_nicks == ["alice", "bob"]
