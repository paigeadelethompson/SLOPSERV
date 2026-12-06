"""Retry helpers for transient model and HTTP failures."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import Runnable

DEFAULT_ATTEMPTS = 3
DEFAULT_BASE_DELAY = 0.5


def invoke_with_retry(
    runnable: Runnable[Any, Any] | Any,
    value: Any,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    base_delay: float = DEFAULT_BASE_DELAY,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Invoke ``runnable`` with exponential backoff.

    Only use this for idempotent calls: a model request that has not produced
    side effects. Tool execution and IRC sends must not be retried blindly.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(attempts):
        try:
            return runnable.invoke(value)
        except Exception:
            if attempt == attempts - 1:
                raise
            sleep(base_delay * (2**attempt))
    raise AssertionError("unreachable")
