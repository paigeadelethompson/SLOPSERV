"""Executor formatting tests."""

from sopel_ai.harness.executor import format_turn_status


def test_format_turn_status() -> None:
    line = format_turn_status(
        model="m:1b",
        elapsed=10.0,
        completion_tokens=150,
        prompt_tokens=1350,
        context_limit=4096,
    )

    assert line == "m:1b - 10.0s - 15.0 tok/s 1.5k (37%) of 4k"


def test_format_turn_status_without_context() -> None:
    line = format_turn_status(
        model="m",
        elapsed=0.0,
        completion_tokens=0,
        prompt_tokens=0,
        context_limit=0,
    )

    assert line == "m - 0.0s - 0.0 tok/s 0 (0%) of ?"
