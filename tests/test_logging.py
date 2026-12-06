"""Structured logging tests."""

from typing import Any

from sopel_ai.logging import log_event


class FakeLogger:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    def info(self, message: Any, *args: Any, **kwargs: Any) -> None:
        self.calls.append((message, args, kwargs))


def test_log_event_redacts_secrets_and_drops_empty_fields() -> None:
    logger = FakeLogger()

    log_event(
        logger,
        "turn",
        nick="alice",
        api_key="super-secret",
        access_token="token",
        empty=None,
    )

    message, args, kwargs = logger.calls[0]
    assert message == "event=%s %s"
    assert "api_key='***'" in args[1]
    assert "access_token='***'" in args[1]
    assert "empty" not in args[1]
    assert kwargs["extra"]["structured"] == {
        "event": "turn",
        "nick": "alice",
        "api_key": "***",
        "access_token": "***",
    }
