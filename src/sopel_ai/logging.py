"""Structured logging helpers built on Sopel's logger."""

from __future__ import annotations

from typing import Any

from sopel.logger import get_logger

_SECRET_MARKERS = ("key", "token", "secret", "password", "credential")


def get_plugin_logger(name: str) -> Any:
    """Return a Sopel-configured logger."""
    return get_logger(name)


def log_event(logger: Any, event: str, **fields: Any) -> None:
    """Log a structured event without secrets or empty fields.

    The ``structured`` extra can be consumed by a JSON formatter; the plain
    text form stays readable with Sopel's default formatter.
    """
    safe: dict[str, Any] = {}
    for key, value in fields.items():
        if value is None:
            continue
        if any(marker in key.lower() for marker in _SECRET_MARKERS):
            safe[key] = "***"
        else:
            safe[key] = value
    rendered = " ".join(f"{key}={value!r}" for key, value in safe.items())
    logger.info(
        "event=%s %s",
        event,
        rendered,
        extra={"structured": {"event": event, **safe}},
    )
