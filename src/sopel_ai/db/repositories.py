"""Repositories for plugin state stored in Sopel's database."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from sopel_ai.db.schema import (
    ai_checkpoint_writes,
    ai_checkpoints,
    ai_messages,
    ai_sandbox_runs,
    ai_session_members,
    ai_sessions,
    ai_user_state,
    utcnow,
)

MemberRole = Literal["editor"]


class SessionNameConflict(ValueError):
    """Raised when a user already has a session with the requested name."""


class SessionNotFound(LookupError):
    """Raised when a session does not exist."""


@dataclass(frozen=True)
class SessionRecord:
    id: str
    network: str
    owner_nick: str
    owner_account: str | None
    name: str
    title: str
    model: str | None
    summary: str
    summary_tokens: int
    context_tokens: int
    message_count: int
    archived: bool
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class MemberRecord:
    session_id: str
    nick: str
    role: str
    granted_by: str
    granted_at: datetime


@dataclass(frozen=True)
class MessageRecord:
    id: int
    session_id: str
    seq: int
    role: str
    author_nick: str | None
    content: str
    reasoning: str | None
    tool_calls: str | None
    tool_call_id: str | None
    tool_name: str | None
    token_count: int
    created_at: datetime


@dataclass(frozen=True)
class SandboxRunRecord:
    id: int
    network: str
    channel: str
    session_id: str | None
    nick: str
    code: str
    status: str
    stdout: str
    stderr: str
    result: str | None
    duration_ms: int
    created_at: datetime


def _session_from_row(row: Any) -> SessionRecord:
    return SessionRecord(
        id=row.id,
        network=row.network,
        owner_nick=row.owner_nick,
        owner_account=row.owner_account,
        name=row.name,
        title=row.title,
        model=row.model,
        summary=row.summary,
        summary_tokens=row.summary_tokens,
        context_tokens=row.context_tokens,
        message_count=row.message_count,
        archived=row.archived,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _member_from_row(row: Any) -> MemberRecord:
    return MemberRecord(
        session_id=row.session_id,
        nick=row.nick,
        role=row.role,
        granted_by=row.granted_by,
        granted_at=row.granted_at,
    )


def _message_from_row(row: Any) -> MessageRecord:
    return MessageRecord(
        id=row.id,
        session_id=row.session_id,
        seq=row.seq,
        role=row.role,
        author_nick=row.author_nick,
        content=row.content,
        reasoning=row.reasoning,
        tool_calls=row.tool_calls,
        tool_call_id=row.tool_call_id,
        tool_name=row.tool_name,
        token_count=row.token_count,
        created_at=row.created_at,
    )


class SessionRepository:
    """Read and write sessions, memberships, and active-session state."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @property
    def engine(self) -> Engine:
        return self._engine

    def get(self, session_id: str) -> SessionRecord | None:
        with self._engine.connect() as connection:
            row = connection.execute(
                select(ai_sessions).where(ai_sessions.c.id == session_id)
            ).fetchone()
        return _session_from_row(row) if row is not None else None

    def find(self, network: str, owner_nick: str, name: str) -> SessionRecord | None:
        with self._engine.connect() as connection:
            row = connection.execute(
                select(ai_sessions).where(
                    ai_sessions.c.network == network,
                    ai_sessions.c.owner_nick == owner_nick,
                    ai_sessions.c.name == name,
                )
            ).fetchone()
        return _session_from_row(row) if row is not None else None

    def create(
        self,
        *,
        network: str,
        owner_nick: str,
        name: str,
        model: str | None = None,
        owner_account: str | None = None,
        title: str = "",
    ) -> SessionRecord:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("session name cannot be empty")
        if len(clean_name) > 128:
            raise ValueError("session name is too long")

        session_id = uuid4().hex
        now = utcnow()
        try:
            with self._engine.begin() as connection:
                connection.execute(
                    ai_sessions.insert().values(
                        id=session_id,
                        network=network,
                        owner_nick=owner_nick,
                        owner_account=owner_account,
                        name=clean_name,
                        title=title,
                        model=model,
                        summary="",
                        summary_tokens=0,
                        context_tokens=0,
                        message_count=0,
                        archived=False,
                        created_at=now,
                        updated_at=now,
                    )
                )
        except IntegrityError as exc:
            raise SessionNameConflict(f"session name {clean_name!r} is already used") from exc

        session = self.get(session_id)
        if session is None:
            raise SessionNotFound(session_id)
        return session

    def rename(self, session_id: str, name: str) -> SessionRecord:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("session name cannot be empty")
        if len(clean_name) > 128:
            raise ValueError("session name is too long")

        try:
            with self._engine.begin() as connection:
                result = connection.execute(
                    update(ai_sessions)
                    .where(ai_sessions.c.id == session_id)
                    .values(name=clean_name, updated_at=utcnow())
                )
        except IntegrityError as exc:
            raise SessionNameConflict(f"session name {clean_name!r} is already used") from exc

        if result.rowcount == 0:
            raise SessionNotFound(session_id)
        session = self.get(session_id)
        if session is None:
            raise SessionNotFound(session_id)
        return session

    def list_accessible(
        self, network: str, nick: str, *, include_archived: bool = False
    ) -> list[SessionRecord]:
        shared_ids = select(ai_session_members.c.session_id).where(
            ai_session_members.c.nick == nick
        )
        statement = select(ai_sessions).where(
            ai_sessions.c.network == network,
            or_(
                ai_sessions.c.owner_nick == nick,
                ai_sessions.c.id.in_(shared_ids),
            ),
        )
        if not include_archived:
            statement = statement.where(ai_sessions.c.archived.is_(False))
        statement = statement.order_by(ai_sessions.c.updated_at.desc())

        with self._engine.connect() as connection:
            rows = connection.execute(statement).fetchall()
        return [_session_from_row(row) for row in rows]

    def delete(self, session_id: str) -> bool:
        with self._engine.begin() as connection:
            exists = connection.execute(
                select(ai_sessions.c.id).where(ai_sessions.c.id == session_id)
            ).fetchone()
            if exists is None:
                return False
            connection.execute(
                update(ai_user_state)
                .where(ai_user_state.c.active_session_id == session_id)
                .values(active_session_id=None, updated_at=utcnow())
            )
            connection.execute(delete(ai_messages).where(ai_messages.c.session_id == session_id))
            connection.execute(
                delete(ai_session_members).where(ai_session_members.c.session_id == session_id)
            )
            connection.execute(
                delete(ai_checkpoint_writes).where(ai_checkpoint_writes.c.thread_id == session_id)
            )
            connection.execute(
                delete(ai_checkpoints).where(ai_checkpoints.c.thread_id == session_id)
            )
            connection.execute(delete(ai_sessions).where(ai_sessions.c.id == session_id))
        return True

    def set_archived(self, session_id: str, archived: bool) -> bool:
        with self._engine.begin() as connection:
            result = connection.execute(
                update(ai_sessions)
                .where(ai_sessions.c.id == session_id)
                .values(archived=archived, updated_at=utcnow())
            )
        return bool(result.rowcount)

    def clear_active_for_session(self, session_id: str) -> int:
        with self._engine.begin() as connection:
            result = connection.execute(
                update(ai_user_state)
                .where(ai_user_state.c.active_session_id == session_id)
                .values(active_session_id=None, updated_at=utcnow())
            )
        return int(result.rowcount)

    def set_model(self, session_id: str, model: str | None) -> bool:
        with self._engine.begin() as connection:
            result = connection.execute(
                update(ai_sessions)
                .where(ai_sessions.c.id == session_id)
                .values(model=model, updated_at=utcnow())
            )
        return bool(result.rowcount)

    def set_title(self, session_id: str, title: str) -> bool:
        with self._engine.begin() as connection:
            result = connection.execute(
                update(ai_sessions)
                .where(ai_sessions.c.id == session_id)
                .values(title=title, updated_at=utcnow())
            )
        return bool(result.rowcount)

    def set_summary(self, session_id: str, summary: str, summary_tokens: int) -> bool:
        with self._engine.begin() as connection:
            result = connection.execute(
                update(ai_sessions)
                .where(ai_sessions.c.id == session_id)
                .values(
                    summary=summary,
                    summary_tokens=summary_tokens,
                    updated_at=utcnow(),
                )
            )
        return bool(result.rowcount)

    def set_context_tokens(self, session_id: str, tokens: int) -> bool:
        with self._engine.begin() as connection:
            result = connection.execute(
                update(ai_sessions)
                .where(ai_sessions.c.id == session_id)
                .values(context_tokens=tokens)
            )
        return bool(result.rowcount)

    def touch(self, session_id: str) -> bool:
        with self._engine.begin() as connection:
            result = connection.execute(
                update(ai_sessions)
                .where(ai_sessions.c.id == session_id)
                .values(updated_at=utcnow())
            )
        return bool(result.rowcount)

    def add_member(
        self,
        session_id: str,
        nick: str,
        *,
        granted_by: str,
        role: MemberRole = "editor",
    ) -> None:
        now = utcnow()
        with self._engine.begin() as connection:
            exists = connection.execute(
                select(ai_session_members.c.nick).where(
                    ai_session_members.c.session_id == session_id,
                    ai_session_members.c.nick == nick,
                )
            ).fetchone()
            if exists is None:
                connection.execute(
                    ai_session_members.insert().values(
                        session_id=session_id,
                        nick=nick,
                        role=role,
                        granted_by=granted_by,
                        granted_at=now,
                    )
                )
            else:
                connection.execute(
                    update(ai_session_members)
                    .where(
                        ai_session_members.c.session_id == session_id,
                        ai_session_members.c.nick == nick,
                    )
                    .values(role=role, granted_by=granted_by, granted_at=now)
                )

    def remove_member(self, session_id: str, nick: str) -> bool:
        with self._engine.begin() as connection:
            result = connection.execute(
                delete(ai_session_members).where(
                    ai_session_members.c.session_id == session_id,
                    ai_session_members.c.nick == nick,
                )
            )
        return bool(result.rowcount)

    def list_members(self, session_id: str) -> list[MemberRecord]:
        with self._engine.connect() as connection:
            rows = connection.execute(
                select(ai_session_members)
                .where(ai_session_members.c.session_id == session_id)
                .order_by(ai_session_members.c.granted_at)
            ).fetchall()
        return [_member_from_row(row) for row in rows]

    def role_for(self, session_id: str, nick: str) -> str | None:
        session = self.get(session_id)
        if session is None:
            return None
        if session.owner_nick == nick:
            return "owner"
        with self._engine.connect() as connection:
            row = connection.execute(
                select(ai_session_members.c.role).where(
                    ai_session_members.c.session_id == session_id,
                    ai_session_members.c.nick == nick,
                )
            ).fetchone()
        return str(row[0]) if row is not None else None

    def can_access(self, session_id: str, nick: str) -> bool:
        return self.role_for(session_id, nick) is not None

    def set_active(self, network: str, nick: str, session_id: str | None) -> None:
        now = utcnow()
        with self._engine.begin() as connection:
            exists = connection.execute(
                select(ai_user_state.c.nick).where(
                    ai_user_state.c.network == network,
                    ai_user_state.c.nick == nick,
                )
            ).fetchone()
            if exists is None:
                connection.execute(
                    ai_user_state.insert().values(
                        network=network,
                        nick=nick,
                        active_session_id=session_id,
                        updated_at=now,
                    )
                )
            else:
                connection.execute(
                    update(ai_user_state)
                    .where(
                        ai_user_state.c.network == network,
                        ai_user_state.c.nick == nick,
                    )
                    .values(active_session_id=session_id, updated_at=now)
                )

    def get_active_id(self, network: str, nick: str) -> str | None:
        with self._engine.connect() as connection:
            row = connection.execute(
                select(ai_user_state.c.active_session_id).where(
                    ai_user_state.c.network == network,
                    ai_user_state.c.nick == nick,
                )
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return str(row[0])

    def get_active(self, network: str, nick: str) -> SessionRecord | None:
        session_id = self.get_active_id(network, nick)
        return self.get(session_id) if session_id is not None else None

    def clear_active(self, network: str, nick: str) -> None:
        self.set_active(network, nick, None)


class MessageRepository:
    """Append and read the canonical transcript."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @property
    def engine(self) -> Engine:
        return self._engine

    def append(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        author_nick: str | None = None,
        reasoning: str | None = None,
        tool_calls: str | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        token_count: int = 0,
    ) -> int:
        now = utcnow()
        with self._engine.begin() as connection:
            session = connection.execute(
                select(ai_sessions.c.id).where(ai_sessions.c.id == session_id)
            ).fetchone()
            if session is None:
                raise SessionNotFound(session_id)

            max_seq = connection.execute(
                select(func.coalesce(func.max(ai_messages.c.seq), 0)).where(
                    ai_messages.c.session_id == session_id
                )
            ).scalar()
            seq = int(max_seq or 0) + 1
            result = connection.execute(
                ai_messages.insert().values(
                    session_id=session_id,
                    seq=seq,
                    role=role,
                    author_nick=author_nick,
                    content=content,
                    reasoning=reasoning,
                    tool_calls=tool_calls,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    token_count=token_count,
                    created_at=now,
                )
            )
            connection.execute(
                update(ai_sessions)
                .where(ai_sessions.c.id == session_id)
                .values(
                    message_count=ai_sessions.c.message_count + 1,
                    updated_at=now,
                )
            )
        return int(result.inserted_primary_key[0])

    def recent(self, session_id: str, limit: int) -> list[MessageRecord]:
        if limit <= 0:
            return []
        statement = (
            select(ai_messages)
            .where(ai_messages.c.session_id == session_id)
            .order_by(ai_messages.c.seq.desc())
            .limit(limit)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(statement).fetchall()
        return [_message_from_row(row) for row in reversed(rows)]

    def all(self, session_id: str) -> list[MessageRecord]:
        statement = (
            select(ai_messages)
            .where(ai_messages.c.session_id == session_id)
            .order_by(ai_messages.c.seq)
        )
        with self._engine.connect() as connection:
            rows = connection.execute(statement).fetchall()
        return [_message_from_row(row) for row in rows]

    def count(self, session_id: str) -> int:
        with self._engine.connect() as connection:
            count = connection.execute(
                select(func.count())
                .select_from(ai_messages)
                .where(ai_messages.c.session_id == session_id)
            ).scalar()
        return int(count or 0)

    def delete_for_session(self, session_id: str) -> int:
        with self._engine.begin() as connection:
            result = connection.execute(
                delete(ai_messages).where(ai_messages.c.session_id == session_id)
            )
        return int(result.rowcount)


class SandboxRunRepository:
    """Record and prune sandbox execution audit rows."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @property
    def engine(self) -> Engine:
        return self._engine

    def record(
        self,
        *,
        network: str,
        channel: str,
        nick: str,
        code: str,
        status: str,
        session_id: str | None = None,
        stdout: str = "",
        stderr: str = "",
        result: str | None = None,
        duration_ms: int = 0,
    ) -> int:
        with self._engine.begin() as connection:
            insert_result = connection.execute(
                ai_sandbox_runs.insert().values(
                    network=network,
                    channel=channel,
                    session_id=session_id,
                    nick=nick,
                    code=code,
                    status=status,
                    stdout=stdout,
                    stderr=stderr,
                    result=result,
                    duration_ms=duration_ms,
                    created_at=utcnow(),
                )
            )
        return int(insert_result.inserted_primary_key[0])

    def prune(self, before: datetime) -> int:
        with self._engine.begin() as connection:
            result = connection.execute(
                delete(ai_sandbox_runs).where(ai_sandbox_runs.c.created_at < before)
            )
        return int(result.rowcount)
