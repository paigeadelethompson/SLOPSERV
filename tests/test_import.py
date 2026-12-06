"""Package smoke tests."""

from sopel_ai import __version__, plugin


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_lifecycle_hooks_are_callable() -> None:
    assert callable(plugin.setup)
    assert callable(plugin.shutdown)
