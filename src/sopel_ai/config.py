"""Configuration for the AI plugin.

Values come from the Sopel ``[ai]`` section, overridden by ``SOPEL_AI_*``
environment variables.
"""

from __future__ import annotations

import os
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sopel.config.types import BooleanAttribute, ListAttribute, StaticSection, ValidatedAttribute


class AISection(StaticSection):  # type: ignore[misc]
    """The ``[ai]`` section of Sopel's configuration file."""

    provider = ValidatedAttribute("provider", str, default="ollama")
    ollama_base_url = ValidatedAttribute("ollama_base_url", str, default="http://127.0.0.1:11434")
    embedding_backend = ValidatedAttribute("embedding_backend", str, default="model2vec")
    embedding_model = ValidatedAttribute("embedding_model", str, default="")
    default_model = ValidatedAttribute("default_model", str, default="")
    system_prompt_file = ValidatedAttribute("system_prompt_file", str, default="")
    prompt_prefix = ValidatedAttribute("prompt_prefix", str, default=";")
    command_prefix = ValidatedAttribute("command_prefix", str, default=";;")
    show_reasoning = BooleanAttribute("show_reasoning", default=True)
    reasoning_color = ValidatedAttribute("reasoning_color", int, default=14)
    reasoning_prefix = ValidatedAttribute("reasoning_prefix", str, default="∴")
    reasoning_flush_interval = ValidatedAttribute("reasoning_flush_interval", float, default=1.5)
    reasoning_max_lines = ValidatedAttribute("reasoning_max_lines", int, default=20)
    auto_summary_threshold = ValidatedAttribute("auto_summary_threshold", float, default=0.8)
    summary_keep_messages = ValidatedAttribute("summary_keep_messages", int, default=12)
    summary_target_tokens = ValidatedAttribute("summary_target_tokens", int, default=2048)
    max_context_override = ValidatedAttribute("max_context_override", int, default=0)
    context_reserve_tokens = ValidatedAttribute("context_reserve_tokens", int, default=-1)
    request_timeout = ValidatedAttribute("request_timeout", int, default=120)
    max_tool_iterations = ValidatedAttribute("max_tool_iterations", int, default=12)
    turn_queue_depth = ValidatedAttribute("turn_queue_depth", int, default=4)
    tool_output_max_chars = ValidatedAttribute("tool_output_max_chars", int, default=6000)
    sandbox_enabled = BooleanAttribute("sandbox_enabled", default=True)
    sandbox_timeout = ValidatedAttribute("sandbox_timeout", int, default=30)
    sandbox_memory_mb = ValidatedAttribute("sandbox_memory_mb", int, default=512)
    sandbox_max_processes = ValidatedAttribute("sandbox_max_processes", int, default=4)
    sandbox_idle_timeout = ValidatedAttribute("sandbox_idle_timeout", int, default=1800)
    sandbox_audit_retention_days = ValidatedAttribute(
        "sandbox_audit_retention_days", int, default=30
    )
    browser_enabled = BooleanAttribute("browser_enabled", default=True)
    browser_engine = ValidatedAttribute("browser_engine", str, default="firefox")
    browser_binary = ValidatedAttribute("browser_binary", str, default="")
    browser_driver = ValidatedAttribute("browser_driver", str, default="")
    browser_block_private = BooleanAttribute("browser_block_private", default=True)
    browser_headless = BooleanAttribute("browser_headless", default=True)
    browser_timeout = ValidatedAttribute("browser_timeout", int, default=30)
    browser_max_sessions = ValidatedAttribute("browser_max_sessions", int, default=2)
    browser_idle_timeout = ValidatedAttribute("browser_idle_timeout", int, default=900)
    allowed_nicks = ListAttribute("allowed_nicks", default=[])


class Settings(BaseSettings):
    """Validated runtime settings for the plugin."""

    model_config = SettingsConfigDict(
        env_prefix="SOPEL_AI_",
        case_sensitive=False,
        extra="ignore",
    )

    provider: Literal["ollama"] = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_backend: Literal["model2vec", "ollama", "none"] = "model2vec"
    embedding_model: str = ""
    default_model: str = ""
    system_prompt_file: str = ""
    prompt_prefix: str = ";"
    command_prefix: str = ";;"
    show_reasoning: bool = True
    reasoning_color: int = 14
    reasoning_prefix: str = "∴"
    reasoning_flush_interval: float = 1.5
    reasoning_max_lines: int = 20
    auto_summary_threshold: float = 0.8
    summary_keep_messages: int = 12
    summary_target_tokens: int = 2048
    max_context_override: int = 0
    context_reserve_tokens: int = -1
    request_timeout: int = 120
    max_tool_iterations: int = 12
    turn_queue_depth: int = 4
    tool_output_max_chars: int = 6000
    sandbox_enabled: bool = True
    sandbox_timeout: int = 30
    sandbox_memory_mb: int = 512
    sandbox_max_processes: int = 4
    sandbox_idle_timeout: int = 1800
    sandbox_audit_retention_days: int = 30
    browser_enabled: bool = True
    browser_engine: Literal["firefox", "chromium"] = "firefox"
    browser_binary: str = ""
    browser_driver: str = ""
    browser_block_private: bool = True
    browser_headless: bool = True
    browser_timeout: int = 30
    browser_max_sessions: int = 2
    browser_idle_timeout: int = 900
    allowed_nicks: list[str] = Field(default_factory=list)

    @field_validator("ollama_base_url")
    @classmethod
    def _validate_ollama_url(cls, value: str) -> str:
        url = value.strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise ValueError("ollama_base_url must start with http:// or https://")
        return url

    @field_validator("prompt_prefix", "command_prefix")
    @classmethod
    def _validate_prefix(cls, value: str) -> str:
        if not value or any(char.isspace() for char in value):
            raise ValueError("prefixes must be non-empty and contain no whitespace")
        return value

    @field_validator("reasoning_color")
    @classmethod
    def _validate_reasoning_color(cls, value: int) -> int:
        if not 0 <= value <= 15:
            raise ValueError("reasoning_color must be between 0 and 15")
        return value

    @field_validator("context_reserve_tokens")
    @classmethod
    def _validate_context_reserve(cls, value: int) -> int:
        if value < -1:
            raise ValueError("context_reserve_tokens must be -1 or greater")
        return value

    @field_validator("auto_summary_threshold")
    @classmethod
    def _validate_summary_threshold(cls, value: float) -> float:
        if not 0.1 <= value <= 0.95:
            raise ValueError("auto_summary_threshold must be between 0.1 and 0.95")
        return value

    @field_validator(
        "summary_keep_messages",
        "summary_target_tokens",
        "request_timeout",
        "max_tool_iterations",
        "turn_queue_depth",
        "tool_output_max_chars",
        "sandbox_timeout",
        "sandbox_memory_mb",
        "sandbox_max_processes",
        "browser_timeout",
        "browser_max_sessions",
    )
    @classmethod
    def _validate_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be greater than zero")
        return value

    @field_validator(
        "max_context_override",
        "sandbox_idle_timeout",
        "sandbox_audit_retention_days",
    )
    @classmethod
    def _validate_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("value must be zero or greater")
        return value

    @field_validator("reasoning_flush_interval")
    @classmethod
    def _validate_flush_interval(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("reasoning_flush_interval must be greater than zero")
        return value

    @field_validator("reasoning_max_lines")
    @classmethod
    def _validate_reasoning_lines(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("reasoning_max_lines must be greater than zero")
        return value

    @field_validator("allowed_nicks")
    @classmethod
    def _clean_allowed_nicks(cls, value: list[str]) -> list[str]:
        return [nick.strip() for nick in value if nick.strip()]

    @model_validator(mode="after")
    def _validate_prefixes(self) -> Self:
        if self.prompt_prefix == self.command_prefix:
            raise ValueError("prompt_prefix and command_prefix must differ")
        return self


def _environment_keys() -> set[str]:
    return {key.upper() for key in os.environ}


def load_settings(section: object | None = None) -> Settings:
    """Merge the Sopel section, environment overrides, and defaults.

    Precedence is ``SOPEL_AI_*`` environment variables, then the ``[ai]``
    section, then model defaults.
    """
    env_settings = Settings()
    values: dict[str, Any] = {}
    if section is not None:
        for name in Settings.model_fields:
            if hasattr(section, name):
                value = getattr(section, name)
                if value is not None:
                    values[name] = value

    environment = _environment_keys()
    for name in Settings.model_fields:
        if f"SOPEL_AI_{name}".upper() in environment:
            values[name] = getattr(env_settings, name)

    return Settings(**values)
