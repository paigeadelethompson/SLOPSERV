"""SQLAlchemy tables stored in Sopel's existing database."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

metadata = MetaData()


def utcnow() -> datetime:
    """Return the current UTC time."""
    return datetime.now(UTC)


ai_meta = Table(
    "ai_meta",
    metadata,
    Column("key", String(64), primary_key=True),
    Column("value", Text, nullable=False),
)

ai_sessions = Table(
    "ai_sessions",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("network", String(255), nullable=False),
    Column("owner_nick", String(255), nullable=False),
    Column("owner_account", String(255), nullable=True),
    Column("name", String(128), nullable=False),
    Column("title", Text, nullable=False, default=""),
    Column("model", String(255), nullable=True),
    Column("summary", Text, nullable=False, default=""),
    Column("summary_tokens", Integer, nullable=False, default=0),
    Column("context_tokens", Integer, nullable=False, default=0),
    Column("message_count", Integer, nullable=False, default=0),
    Column("archived", Boolean, nullable=False, default=False),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    UniqueConstraint("network", "owner_nick", "name", name="uq_ai_sessions_owner_name"),
    Index("ix_ai_sessions_owner", "network", "owner_nick"),
    Index("ix_ai_sessions_updated", "updated_at"),
)

ai_session_members = Table(
    "ai_session_members",
    metadata,
    Column(
        "session_id",
        String(32),
        ForeignKey("ai_sessions.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("nick", String(255), primary_key=True),
    Column("role", String(32), nullable=False, default="editor"),
    Column("granted_by", String(255), nullable=False),
    Column("granted_at", DateTime, nullable=False),
    Index("ix_ai_session_members_nick", "nick"),
)

ai_messages = Table(
    "ai_messages",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column(
        "session_id",
        String(32),
        ForeignKey("ai_sessions.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("seq", Integer, nullable=False),
    Column("role", String(32), nullable=False),
    Column("author_nick", String(255), nullable=True),
    Column("content", Text, nullable=False, default=""),
    Column("reasoning", Text, nullable=True),
    Column("tool_calls", Text, nullable=True),
    Column("tool_call_id", String(255), nullable=True),
    Column("tool_name", String(255), nullable=True),
    Column("token_count", Integer, nullable=False, default=0),
    Column("created_at", DateTime, nullable=False),
    UniqueConstraint("session_id", "seq", name="uq_ai_messages_session_seq"),
    Index("ix_ai_messages_session", "session_id", "seq"),
)

ai_user_state = Table(
    "ai_user_state",
    metadata,
    Column("network", String(255), primary_key=True),
    Column("nick", String(255), primary_key=True),
    Column(
        "active_session_id",
        String(32),
        ForeignKey("ai_sessions.id", ondelete="SET NULL"),
        nullable=True,
    ),
    Column("updated_at", DateTime, nullable=False),
)

ai_checkpoints = Table(
    "ai_checkpoints",
    metadata,
    Column("thread_id", String(255), primary_key=True),
    Column("checkpoint_ns", String(255), primary_key=True, default=""),
    Column("checkpoint_id", String(255), primary_key=True),
    Column("parent_checkpoint_id", String(255), nullable=True),
    Column("type", String(64), nullable=False),
    Column("checkpoint", LargeBinary, nullable=False),
    Column("metadata_type", String(64), nullable=False),
    Column("metadata", LargeBinary, nullable=False),
    Index("ix_ai_checkpoints_thread", "thread_id", "checkpoint_ns"),
)

ai_checkpoint_writes = Table(
    "ai_checkpoint_writes",
    metadata,
    Column("thread_id", String(255), primary_key=True),
    Column("checkpoint_ns", String(255), primary_key=True, default=""),
    Column("checkpoint_id", String(255), primary_key=True),
    Column("task_id", String(255), primary_key=True),
    Column("idx", Integer, primary_key=True),
    Column("task_path", String(255), primary_key=True, default=""),
    Column("channel", String(255), nullable=False),
    Column("type", String(64), nullable=True),
    Column("blob", LargeBinary, nullable=False),
)

ai_sandbox_runs = Table(
    "ai_sandbox_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("network", String(255), nullable=False),
    Column("channel", String(255), nullable=False),
    Column("session_id", String(32), nullable=True),
    Column("nick", String(255), nullable=False),
    Column("code", Text, nullable=False),
    Column("status", String(32), nullable=False),
    Column("stdout", Text, nullable=False, default=""),
    Column("stderr", Text, nullable=False, default=""),
    Column("result", Text, nullable=True),
    Column("duration_ms", Integer, nullable=False, default=0),
    Column("created_at", DateTime, nullable=False),
    Index("ix_ai_sandbox_runs_channel", "network", "channel", "created_at"),
)
