"""Session manager tests."""

import pytest
from sqlalchemy.engine import Engine

from sopel_ai.db.migrations import ensure_schema
from sopel_ai.db.repositories import SessionRepository
from sopel_ai.sessions.manager import (
    Identity,
    SessionAccessError,
    SessionManager,
    SessionNameError,
    SessionReferenceError,
    normalize_nick,
    validate_session_name,
)


@pytest.fixture
def manager(engine: Engine) -> SessionManager:
    ensure_schema(engine)
    return SessionManager(SessionRepository(engine))


@pytest.fixture
def alice() -> Identity:
    return Identity.from_user("Net", "Alice")


@pytest.fixture
def bob() -> Identity:
    return Identity.from_user("net", "bob")


def test_identity_normalization() -> None:
    identity = Identity.from_user(" Net ", "Alice[", account="alice")
    assert identity.network == "net"
    assert identity.nick == "alice{"
    assert identity.account == "alice"
    assert normalize_nick("Bob[]") == "bob{}"

    with pytest.raises(ValueError):
        Identity.from_user("", "alice")
    with pytest.raises(ValueError):
        Identity.from_user("net", " ")


def test_session_name_validation() -> None:
    assert validate_session_name(" main ") == "main"
    assert validate_session_name("a.b-c_1") == "a.b-c_1"
    for invalid in ("", "bad name", "/slash", "a" * 65):
        with pytest.raises(SessionNameError):
            validate_session_name(invalid)


def test_ensure_active_creates_and_reuses_default(manager: SessionManager, alice: Identity) -> None:
    identity = Identity.from_user("net", "alice", account="alice-account")

    first = manager.ensure_active(identity, model="model-a")
    second = manager.ensure_active(identity)

    assert first.id == second.id
    assert first.name == "main"
    assert first.model == "model-a"
    assert first.owner_account == "alice-account"
    assert manager.repository.get_active_id("net", "alice") == first.id


def test_create_and_resolve_references(manager: SessionManager, alice: Identity) -> None:
    alpha = manager.create(alice, "alpha")
    beta = manager.create(alice, "beta")

    assert manager.resolve(alice, "alpha").id == alpha.id
    assert manager.resolve(alice, beta.id[:8]).id == beta.id
    assert manager.resolve(alice, "").id == beta.id

    with pytest.raises(SessionReferenceError):
        manager.resolve(alice, "missing")


def test_shared_session_resolution_and_roles(
    manager: SessionManager, alice: Identity, bob: Identity
) -> None:
    shared = manager.create(bob, "shared")
    manager.share(bob, "shared", "ALICE")

    assert manager.resolve(alice, "shared").id == shared.id
    assert manager.resolve(alice, "bob/shared").id == shared.id
    assert manager.role_for(alice, shared.id) == "editor"
    assert manager.role_for(bob, shared.id) == "owner"

    with pytest.raises(SessionAccessError):
        manager.rename(alice, "shared", "mine")

    manager.share(bob, "shared", "alice")
    assert manager.members(bob, "shared") == ["alice"]


def test_own_name_wins_over_shared_name(
    manager: SessionManager, alice: Identity, bob: Identity
) -> None:
    own = manager.create(alice, "notes")
    shared = manager.create(bob, "notes")
    manager.share(bob, "notes", "alice")

    assert manager.resolve(alice, "notes").id == own.id
    assert manager.resolve(alice, "bob/notes").id == shared.id


def test_ambiguous_shared_name(manager: SessionManager, alice: Identity, bob: Identity) -> None:
    first = manager.create(bob, "notes")
    manager.share(bob, "notes", "alice")
    carol = Identity.from_user("net", "carol")
    second = manager.create(carol, "notes")
    manager.share(carol, "notes", "alice")

    with pytest.raises(SessionReferenceError, match="ambiguous"):
        manager.resolve(alice, "notes")

    assert first.id != second.id


def test_unshare_clears_target_active_session(
    manager: SessionManager, alice: Identity, bob: Identity
) -> None:
    shared = manager.create(bob, "shared")
    manager.share(bob, "shared", "alice")
    manager.switch(alice, "bob/shared")
    assert manager.repository.get_active_id("net", "alice") == shared.id

    _, target, removed = manager.unshare(bob, "shared", "Alice")
    assert removed is True
    assert target == "alice"
    assert manager.repository.get_active_id("net", "alice") is None
    assert manager.unshare(bob, "shared", "alice")[2] is False


def test_revoked_active_session_is_replaced(
    manager: SessionManager, alice: Identity, bob: Identity
) -> None:
    shared = manager.create(bob, "shared")
    manager.share(bob, "shared", "alice")
    manager.switch(alice, "bob/shared")

    manager.repository.remove_member(shared.id, "alice")
    replacement = manager.ensure_active(alice)

    assert replacement.id != shared.id
    assert manager.repository.get_active_id("net", "alice") == replacement.id


def test_delete_requires_owner_and_clears_active(
    manager: SessionManager, alice: Identity, bob: Identity
) -> None:
    shared = manager.create(bob, "shared")
    manager.share(bob, "shared", "alice")
    manager.switch(alice, "bob/shared")

    with pytest.raises(SessionAccessError):
        manager.delete(alice, "bob/shared")

    deleted = manager.delete(bob, "shared")
    assert deleted.id == shared.id
    assert manager.repository.get(shared.id) is None
    assert manager.repository.get_active_id("net", "alice") is None


def test_networks_are_isolated(manager: SessionManager, alice: Identity) -> None:
    manager.create(alice, "alpha")
    other = Identity.from_user("othernet", "alice")

    assert manager.list_sessions(other) == []


def test_set_model(manager: SessionManager, alice: Identity) -> None:
    session = manager.create(alice, "alpha")
    updated = manager.set_model(alice, "alpha", "model-b")
    assert updated.id == session.id
    assert updated.model == "model-b"


def test_archive_requires_owner_and_clears_active(
    manager: SessionManager, alice: Identity, bob: Identity
) -> None:
    session = manager.create(alice, "archive-me")
    manager.switch(alice, "archive-me")
    manager.share(alice, "archive-me", "bob")

    with pytest.raises(SessionAccessError):
        manager.archive(bob, "archive-me")

    archived = manager.archive(alice, "archive-me")
    assert archived.id == session.id
    assert archived.archived is True
    assert manager.repository.get_active_id("net", "alice") is None
    assert all(item.id != session.id for item in manager.list_sessions(alice))

    restored = manager.archive(alice, "archive-me", archived=False)
    assert restored.archived is False
