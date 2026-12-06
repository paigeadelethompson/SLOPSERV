"""Shared test fixtures."""

from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


@pytest.fixture
def engine(tmp_path: pytest.TempPathFactory) -> Iterator[Engine]:
    """A file-backed SQLite engine standing in for Sopel's database."""
    database = tmp_path / "sopel.db"
    engine = create_engine(f"sqlite:///{database}")
    try:
        yield engine
    finally:
        engine.dispose()
