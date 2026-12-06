"""Retention helpers for plugin tables stored in Sopel's database."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.engine import Engine

from sopel_ai.db.schema import (
    ai_checkpoint_writes,
    ai_checkpoints,
    ai_sandbox_runs,
    ai_sessions,
    utcnow,
)


def prune_sandbox_runs(engine: Engine, before: datetime) -> int:
    """Delete sandbox audit rows older than ``before``."""
    with engine.begin() as connection:
        result = connection.execute(
            delete(ai_sandbox_runs).where(ai_sandbox_runs.c.created_at < before)
        )
    return int(result.rowcount)


def prune_orphaned_checkpoints(engine: Engine) -> int:
    """Delete checkpoint rows whose thread no longer maps to a session."""
    deleted = 0
    with engine.begin() as connection:
        session_ids = select(ai_sessions.c.id)
        writes = connection.execute(
            delete(ai_checkpoint_writes).where(~ai_checkpoint_writes.c.thread_id.in_(session_ids))
        )
        checkpoints = connection.execute(
            delete(ai_checkpoints).where(~ai_checkpoints.c.thread_id.in_(session_ids))
        )
        deleted = int(writes.rowcount) + int(checkpoints.rowcount)
    return deleted


def run_retention(
    engine: Engine,
    *,
    audit_retention_days: int,
    now: datetime | None = None,
) -> tuple[int, int]:
    """Prune old audit rows and orphaned checkpoints.

    Returns ``(audit_rows_deleted, checkpoint_rows_deleted)``. An
    ``audit_retention_days`` of zero keeps audit rows indefinitely.
    """
    current = now or utcnow()
    audit_deleted = 0
    if audit_retention_days > 0:
        audit_deleted = prune_sandbox_runs(engine, current - timedelta(days=audit_retention_days))
    checkpoint_deleted = prune_orphaned_checkpoints(engine)
    return audit_deleted, checkpoint_deleted
