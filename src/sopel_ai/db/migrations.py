"""Idempotent schema creation and versioning for the AI tables."""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine

from sopel_ai.db.schema import ai_meta, metadata

SCHEMA_VERSION = 1
_SCHEMA_VERSION_KEY = "schema_version"

Migration = Callable[[Connection], None]

_MIGRATIONS: dict[int, Migration] = {}


class SchemaVersionError(RuntimeError):
    """Raised when the stored schema version cannot be used."""


def _read_version(engine: Engine) -> int | None:
    with engine.connect() as connection:
        row = connection.execute(
            select(ai_meta.c.value).where(ai_meta.c.key == _SCHEMA_VERSION_KEY)
        ).fetchone()
    return int(row[0]) if row is not None else None


def get_schema_version(engine: Engine) -> int | None:
    """Return the stored schema version, if the metadata table exists."""
    return _read_version(engine)


def ensure_schema(engine: Engine) -> int:
    """Create missing tables and apply pending migrations."""
    metadata.create_all(engine, checkfirst=True)
    current = _read_version(engine)

    if current is None:
        with engine.begin() as connection:
            connection.execute(
                ai_meta.insert().values(key=_SCHEMA_VERSION_KEY, value=str(SCHEMA_VERSION))
            )
        return SCHEMA_VERSION

    if current > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"database schema version {current} is newer than supported version {SCHEMA_VERSION}"
        )

    for version in range(current + 1, SCHEMA_VERSION + 1):
        migration = _MIGRATIONS.get(version)
        if migration is None:
            raise SchemaVersionError(f"no migration registered for version {version}")
        with engine.begin() as connection:
            migration(connection)
            connection.execute(
                ai_meta.update()
                .where(ai_meta.c.key == _SCHEMA_VERSION_KEY)
                .values(value=str(version))
            )

    return SCHEMA_VERSION
