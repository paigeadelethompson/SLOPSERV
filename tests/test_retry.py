"""Retry helper tests."""

from typing import Any

import pytest

from sopel_ai.harness.retry import invoke_with_retry


class Flaky:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls: list[Any] = []

    def invoke(self, value: Any) -> str:
        self.calls.append(value)
        if self.failures:
            self.failures -= 1
            raise RuntimeError("temporary")
        return "ok"


def test_invoke_with_retry_exponential_backoff() -> None:
    flaky = Flaky(failures=2)
    sleeps: list[float] = []

    result = invoke_with_retry(flaky, "input", sleep=sleeps.append)

    assert result == "ok"
    assert flaky.calls == ["input", "input", "input"]
    assert sleeps == [0.5, 1.0]


def test_invoke_with_retry_reraises_last_failure() -> None:
    flaky = Flaky(failures=3)
    sleeps: list[float] = []

    with pytest.raises(RuntimeError, match="temporary"):
        invoke_with_retry(flaky, "input", sleep=sleeps.append)

    assert len(flaky.calls) == 3
    assert sleeps == [0.5, 1.0]
