"""Session ownership, sharing, and active-session resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sopel.tools.identifiers import Identifier

from sopel_ai.db.repositories import (
    MemberRole,
    SessionNameConflict,
    SessionRecord,
    SessionRepository,
)

_SESSION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class SessionReferenceError(LookupError):
    """Raised when a session reference is unknown or inaccessible."""


class SessionAccessError(PermissionError):
    """Raised when a user is known but lacks the required role."""


class SessionNameError(ValueError):
    """Raised when a session name is invalid."""


@dataclass(frozen=True)
class Identity:
    """A normalized IRC user identity."""

    network: str
    nick: str
    account: str | None = None

    @classmethod
    def from_user(cls, network: str, nick: str, account: str | None = None) -> Identity:
        return cls(
            network=normalize_network(network),
            nick=normalize_nick(nick),
            account=account,
        )


def normalize_network(network: str) -> str:
    """Normalize a network name for database keys."""
    clean = network.strip().lower()
    if not clean:
        raise ValueError("network cannot be empty")
    return clean


def normalize_nick(nick: str) -> str:
    """Normalize a nick using Sopel's IRC casemapping."""
    clean = nick.strip()
    if not clean or any(char.isspace() for char in clean):
        raise ValueError("nick cannot be empty or contain whitespace")
    return str(Identifier(clean).lower())


def validate_session_name(name: str) -> str:
    """Validate and return a session name."""
    clean = name.strip()
    if not _SESSION_NAME.fullmatch(clean):
        raise SessionNameError(
            "session names must be 1-64 characters, start alphanumeric, and "
            "contain only letters, digits, '_', '-', or '.'"
        )
    return clean


class SessionManager:
    """Apply ownership and sharing rules on top of the session repository."""

    def __init__(
        self,
        sessions: SessionRepository,
        *,
        default_session_name: str = "main",
    ) -> None:
        self._sessions = sessions
        self._default_name = validate_session_name(default_session_name)

    @property
    def repository(self) -> SessionRepository:
        return self._sessions

    def ensure_active(self, identity: Identity, *, model: str | None = None) -> SessionRecord:
        """Return the active session, creating a default one if needed."""
        active = self._sessions.get_active(identity.network, identity.nick)
        if (
            active is not None
            and not active.archived
            and self._sessions.can_access(active.id, identity.nick)
        ):
            return active
        if active is not None:
            self._sessions.clear_active(identity.network, identity.nick)

        session = self._sessions.find(identity.network, identity.nick, self._default_name)
        if session is None:
            try:
                session = self._sessions.create(
                    network=identity.network,
                    owner_nick=identity.nick,
                    owner_account=identity.account,
                    name=self._default_name,
                    model=model,
                )
            except SessionNameConflict:
                session = self._sessions.find(identity.network, identity.nick, self._default_name)
                if session is None:
                    raise
        self._sessions.set_active(identity.network, identity.nick, session.id)
        return session

    def create(
        self,
        identity: Identity,
        name: str,
        *,
        model: str | None = None,
        activate: bool = True,
    ) -> SessionRecord:
        """Create a session owned by ``identity``."""
        clean_name = validate_session_name(name)
        session = self._sessions.create(
            network=identity.network,
            owner_nick=identity.nick,
            owner_account=identity.account,
            name=clean_name,
            model=model,
        )
        if activate:
            self._sessions.set_active(identity.network, identity.nick, session.id)
        return session

    def resolve(self, identity: Identity, reference: str) -> SessionRecord:
        """Resolve a name, ``owner/name``, or id prefix for a user."""
        clean = reference.strip()
        if not clean:
            return self.ensure_active(identity)

        exact = self._sessions.get(clean)
        if exact is not None and self._sessions.can_access(exact.id, identity.nick):
            return exact

        if "/" in clean:
            owner_part, name_part = clean.split("/", 1)
            try:
                owner = normalize_nick(owner_part)
            except ValueError as exc:
                raise SessionReferenceError("session not found or not accessible") from exc
            session = self._sessions.find(identity.network, owner, name_part.strip())
            if session is not None and self._sessions.can_access(session.id, identity.nick):
                return session
            raise SessionReferenceError("session not found or not accessible")

        own = self._sessions.find(identity.network, identity.nick, clean)
        if own is not None:
            return own

        accessible = self._sessions.list_accessible(identity.network, identity.nick)
        by_name = [session for session in accessible if session.name == clean]
        if len(by_name) == 1:
            return by_name[0]
        if len(by_name) > 1:
            choices = ", ".join(f"{session.owner_nick}/{session.name}" for session in by_name)
            raise SessionReferenceError(f"session name is ambiguous; use one of: {choices}")

        by_id = [session for session in accessible if session.id.startswith(clean)]
        if len(by_id) == 1:
            return by_id[0]
        if len(by_id) > 1:
            raise SessionReferenceError("session id prefix is ambiguous")
        raise SessionReferenceError("session not found or not accessible")

    def switch(self, identity: Identity, reference: str) -> SessionRecord:
        """Make a session active for ``identity``."""
        session = self.resolve(identity, reference)
        self._sessions.set_active(identity.network, identity.nick, session.id)
        return session

    def clear_active(self, identity: Identity) -> None:
        self._sessions.clear_active(identity.network, identity.nick)

    def archive(
        self, identity: Identity, reference: str, *, archived: bool = True
    ) -> SessionRecord:
        session = self.resolve(identity, reference)
        self._require_owner(identity, session)
        if not self._sessions.set_archived(session.id, archived):
            raise SessionReferenceError("session not found")
        if archived:
            self._sessions.clear_active_for_session(session.id)
        updated = self._sessions.get(session.id)
        if updated is None:
            raise SessionReferenceError("session not found")
        return updated

    def list_sessions(self, identity: Identity) -> list[SessionRecord]:
        return self._sessions.list_accessible(identity.network, identity.nick)

    def role_for(self, identity: Identity, session_id: str) -> str | None:
        return self._sessions.role_for(session_id, identity.nick)

    def rename(self, identity: Identity, reference: str, new_name: str) -> SessionRecord:
        session = self.resolve(identity, reference)
        self._require_owner(identity, session)
        return self._sessions.rename(session.id, validate_session_name(new_name))

    def delete(self, identity: Identity, reference: str) -> SessionRecord:
        session = self.resolve(identity, reference)
        self._require_owner(identity, session)
        if not self._sessions.delete(session.id):
            raise SessionReferenceError("session not found")
        return session

    def share(
        self,
        identity: Identity,
        reference: str,
        target_nick: str,
        *,
        role: MemberRole = "editor",
    ) -> tuple[SessionRecord, str]:
        session = self.resolve(identity, reference)
        self._require_owner(identity, session)
        target = normalize_nick(target_nick)
        if target == identity.nick:
            raise SessionNameError("cannot share a session with yourself")
        self._sessions.add_member(
            session.id,
            target,
            granted_by=identity.nick,
            role=role,
        )
        return session, target

    def unshare(
        self, identity: Identity, reference: str, target_nick: str
    ) -> tuple[SessionRecord, str, bool]:
        session = self.resolve(identity, reference)
        self._require_owner(identity, session)
        target = normalize_nick(target_nick)
        removed = self._sessions.remove_member(session.id, target)
        if removed and self._sessions.get_active_id(identity.network, target) == session.id:
            self._sessions.clear_active(identity.network, target)
        return session, target, removed

    def members(self, identity: Identity, reference: str) -> list[str]:
        session = self.resolve(identity, reference)
        return [member.nick for member in self._sessions.list_members(session.id)]

    def set_model(self, identity: Identity, reference: str, model: str | None) -> SessionRecord:
        session = self.resolve(identity, reference)
        if not self._sessions.can_access(session.id, identity.nick):
            raise SessionReferenceError("session not found or not accessible")
        self._sessions.set_model(session.id, model)
        updated = self._sessions.get(session.id)
        if updated is None:
            raise SessionReferenceError("session not found")
        return updated

    def _require_owner(self, identity: Identity, session: SessionRecord) -> None:
        if session.owner_nick != identity.nick:
            raise SessionAccessError("only the session owner can do that")
