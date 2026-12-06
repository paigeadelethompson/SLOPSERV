"""Database schema, migration, and repository tests."""

from datetime import timedelta

import pytest
from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from sopel_ai.db.migrations import SCHEMA_VERSION, ensure_schema, get_schema_version
from sopel_ai.db.repositories import (
    MessageRepository,
    SandboxRunRepository,
    SessionNameConflict,
    SessionNotFound,
    SessionRepository,
)
from sopel_ai.db.schema import utcnow


def test_ensure_schema_is_idempotent(engine: Engine) -> None:
    assert ensure_schema(engine) == SCHEMA_VERSION
    assert ensure_schema(engine) == SCHEMA_VERSION
    assert get_schema_version(engine) == SCHEMA_VERSION

    tables = set(inspect(engine).get_table_names())
    assert {
        "ai_meta",
        "ai_sessions",
        "ai_session_members",
        "ai_messages",
        "ai_user_state",
        "ai_checkpoints",
        "ai_checkpoint_writes",
        "ai_sandbox_runs",
    } <= tables


def test_session_lifecycle_and_active_state(engine: Engine) -> None:
    ensure_schema(engine)
    sessions = SessionRepository(engine)

    session = sessions.create(
        network="net",
        owner_nick="alice",
        name="main",
        model="model-a",
    )
    assert sessions.get(session.id) == session
    assert sessions.find("net", "alice", "main") == session
    assert sessions.get_active("net", "alice") is None

    sessions.set_active("net", "alice", session.id)
    assert sessions.get_active_id("net", "alice") == session.id
    assert sessions.get_active("net", "alice") == session

    sessions.set_active("net", "alice", None)
    assert sessions.get_active("net", "alice") is None

    assert sessions.set_model(session.id, "model-b")
    assert sessions.get(session.id).model == "model-b"  # type: ignore[union-attr]

    assert sessions.set_summary(session.id, "summary text", 12)
    updated = sessions.get(session.id)
    assert updated is not None
    assert updated.summary == "summary text"
    assert updated.summary_tokens == 12


def test_session_sharing_and_access(engine: Engine) -> None:
    ensure_schema(engine)
    sessions = SessionRepository(engine)

    owned = sessions.create(network="net", owner_nick="bob", name="research")
    sessions.add_member(owned.id, "alice", granted_by="bob")

    assert sessions.role_for(owned.id, "bob") == "owner"
    assert sessions.role_for(owned.id, "alice") == "editor"
    assert sessions.can_access(owned.id, "alice")
    assert not sessions.can_access(owned.id, "carol")

    accessible = sessions.list_accessible("net", "alice")
    assert [session.id for session in accessible] == [owned.id]

    assert sessions.remove_member(owned.id, "alice")
    assert not sessions.can_access(owned.id, "alice")


def test_session_name_conflict_and_delete(engine: Engine) -> None:
    ensure_schema(engine)
    sessions = SessionRepository(engine)

    first = sessions.create(network="net", owner_nick="alice", name="one")
    sessions.create(network="net", owner_nick="alice", name="two")

    with pytest.raises(SessionNameConflict):
        sessions.rename(first.id, "two")

    sessions.set_active("net", "alice", first.id)
    assert sessions.delete(first.id)
    assert sessions.get(first.id) is None
    assert sessions.get_active("net", "alice") is None
    assert not sessions.delete(first.id)


def test_message_transcript(engine: Engine) -> None:
    ensure_schema(engine)
    sessions = SessionRepository(engine)
    messages = MessageRepository(engine)
    session = sessions.create(network="net", owner_nick="alice", name="main")

    first_id = messages.append(
        session.id,
        "user",
        "hello",
        author_nick="alice",
        token_count=3,
    )
    second_id = messages.append(
        session.id,
        "assistant",
        "hi there",
        reasoning="greeting",
        token_count=5,
    )

    assert messages.count(session.id) == 2
    assert [message.id for message in messages.all(session.id)] == [
        first_id,
        second_id,
    ]
    recent = messages.recent(session.id, 1)
    assert len(recent) == 1
    assert recent[0].id == second_id
    assert recent[0].reasoning == "greeting"

    updated = sessions.get(session.id)
    assert updated is not None
    assert updated.message_count == 2

    with pytest.raises(SessionNotFound):
        messages.append("missing", "user", "nope")


def test_sandbox_run_audit_and_prune(engine: Engine) -> None:
    ensure_schema(engine)
    runs = SandboxRunRepository(engine)

    run_id = runs.record(
        network="net",
        channel="#chan",
        nick="alice",
        code="print('hello')",
        status="ok",
        stdout="hello\n",
        duration_ms=4,
    )
    assert run_id > 0
    assert runs.prune(utcnow() + timedelta(days=1)) == 1
    assert runs.prune(utcnow() + timedelta(days=1)) == 0
