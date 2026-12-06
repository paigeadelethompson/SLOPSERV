"""Retention tests for plugin tables."""

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.engine import Engine

from sopel_ai.db.maintenance import run_retention
from sopel_ai.db.migrations import ensure_schema
from sopel_ai.db.repositories import SandboxRunRepository, SessionRepository
from sopel_ai.db.schema import (
    ai_checkpoint_writes,
    ai_checkpoints,
    utcnow,
)


def _insert_checkpoint(engine: Engine, thread_id: str, checkpoint_id: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            ai_checkpoints.insert().values(
                thread_id=thread_id,
                checkpoint_ns="",
                checkpoint_id=checkpoint_id,
                type="json",
                checkpoint=b"checkpoint",
                metadata_type="json",
                metadata=b"metadata",
            )
        )
        connection.execute(
            ai_checkpoint_writes.insert().values(
                thread_id=thread_id,
                checkpoint_ns="",
                checkpoint_id=checkpoint_id,
                task_id="task",
                idx=0,
                task_path="",
                channel="messages",
                blob=b"blob",
            )
        )


def test_retention_prunes_audit_and_orphaned_checkpoints(engine: Engine) -> None:
    ensure_schema(engine)
    session = SessionRepository(engine).create(network="net", owner_nick="alice", name="main")
    SandboxRunRepository(engine).record(
        network="net",
        channel="#chan",
        nick="alice",
        code="1 + 1",
        status="ok",
        result="2",
    )
    _insert_checkpoint(engine, session.id, "valid")
    _insert_checkpoint(engine, "orphan-thread", "orphan")

    audit_deleted, checkpoint_deleted = run_retention(
        engine,
        audit_retention_days=30,
        now=utcnow() + timedelta(days=31),
    )

    assert audit_deleted == 1
    assert checkpoint_deleted == 2
    with engine.connect() as connection:
        remaining_threads = {
            row[0] for row in connection.execute(select(ai_checkpoints.c.thread_id))
        }
    assert remaining_threads == {session.id}


def test_retention_can_keep_audit_rows(engine: Engine) -> None:
    ensure_schema(engine)
    SandboxRunRepository(engine).record(
        network="net",
        channel="#chan",
        nick="alice",
        code="pass",
        status="ok",
    )

    audit_deleted, checkpoint_deleted = run_retention(
        engine,
        audit_retention_days=0,
        now=utcnow() + timedelta(days=365),
    )

    assert audit_deleted == 0
    assert checkpoint_deleted == 0
