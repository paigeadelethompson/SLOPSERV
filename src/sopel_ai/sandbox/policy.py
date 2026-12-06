"""RestrictedPython policy and guarded namespace construction."""

from __future__ import annotations

import builtins
from types import CodeType
from typing import Any

from RestrictedPython import compile_restricted_exec  # type: ignore[attr-defined]
from RestrictedPython.Guards import safe_builtins, safe_globals
from RestrictedPython.Limits import limited_builtins
from RestrictedPython.Utilities import utility_builtins

ALLOWED_IMPORTS = frozenset(
    {
        "collections",
        "datetime",
        "functools",
        "itertools",
        "json",
        "math",
        "random",
        "re",
        "statistics",
    }
)


class SandboxCompileError(SyntaxError):
    """Raised when sandboxed code cannot be compiled."""


class _SandboxPrinter:
    def _call_print(self, *args: Any, **kwargs: Any) -> None:
        print(*args, **kwargs)


def _make_printer(_getattr_: Any = None) -> _SandboxPrinter:
    return _SandboxPrinter()


def guarded_import(
    name: str,
    globals: dict[str, Any] | None = None,
    locals: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    """Allow imports only from the sandbox whitelist."""
    root = name.split(".", 1)[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed in the sandbox")
    return builtins.__import__(name, globals, locals, fromlist, level)


def build_builtins() -> dict[str, Any]:
    """Build the restricted builtins mapping."""
    allowed = dict(safe_builtins)
    allowed.update(limited_builtins)
    allowed.update(utility_builtins)
    allowed["__import__"] = guarded_import
    return allowed


def build_namespace() -> dict[str, Any]:
    """Build a fresh guarded global namespace."""
    namespace: dict[str, Any] = dict(safe_globals)
    namespace["__builtins__"] = build_builtins()
    namespace["__name__"] = "__sandbox__"
    namespace["_print_"] = _make_printer
    return namespace


def compile_sandboxed(source: str, filename: str = "<sandbox>") -> CodeType:
    """Compile source with RestrictedPython and return the code object."""
    result = compile_restricted_exec(source, filename)
    if result.code is None:
        details = "; ".join(result.errors) if result.errors else "unknown error"
        raise SandboxCompileError(details)
    return result.code
