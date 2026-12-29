"""The clients and users who may log in. Kept in SQLite, because Qdrant only stores documents.

All SQL is in this file, so another database would change only this file.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, StringConstraints

from docmind.config import Settings
from docmind.domain import Role
from docmind.errors import AccountExistsError, StorageError, UnknownAccountError
from docmind.logging import get_logger

log = get_logger(__name__)

# Without "/", which would break addresses, and "*", which means everyone in the document store.
AccountName = Annotated[
    str, StringConstraints(strip_whitespace=True, max_length=100, pattern=r"^\w[\w .@+-]*$")
]

# Nobody is ever deleted, only turned off. A new user with an old name would otherwise get the
# old user's private documents, and could be let in by an old token.
_TABLES = """
CREATE TABLE IF NOT EXISTS clients (
    name TEXT PRIMARY KEY,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS users (
    client TEXT NOT NULL REFERENCES clients (name),
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    -- Only tokens with this number are valid, so raising it cancels all earlier ones.
    token_version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    PRIMARY KEY (client, name)
) STRICT;
"""


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True)


class Client(_Row):
    name: str
    active: bool
    created_at: AwareDatetime


class User(_Row):
    name: str
    role: Role
    active: bool
    created_at: AwareDatetime


class Login(_Row):
    """What a token is checked against."""

    role: Role
    token_version: int


class Accounts:
    def __init__(self, path: Path) -> None:
        self._path = path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            raise StorageError("cannot open the accounts") from err
        with self._open() as db:
            db.executescript(_TABLES)

    def find_login(self, client: str, user: str) -> Login | None:
        """None unless both the client and the user exist and are turned on."""
        with self._open() as db:
            row = db.execute(
                "SELECT role, token_version FROM users JOIN clients ON clients.name = users.client"
                " WHERE users.client = ? AND users.name = ? AND users.active AND clients.active",
                (client, user),
            ).fetchone()
        return Login(**row) if row else None

    def clients(self) -> list[Client]:
        with self._open() as db:
            rows = db.execute("SELECT name, active, created_at FROM clients ORDER BY name")
            return [Client(**row) for row in rows]

    def users(self, client: str) -> list[User]:
        with self._open() as db:
            _need_client(db, client)
            rows = db.execute(
                "SELECT name, role, active, created_at FROM users WHERE client = ? ORDER BY name",
                (client,),
            )
            return [User(**row) for row in rows]

    def add_client(self, name: str) -> None:
        with self._open() as db:
            try:
                db.execute("INSERT INTO clients (name, created_at) VALUES (?, ?)", (name, _now()))
            except sqlite3.IntegrityError as err:
                raise AccountExistsError("this client exists already") from err
        log.info("client_added", client=name)

    def add_user(self, client: str, name: str, role: Role) -> None:
        with self._open() as db:
            _need_client(db, client)
            try:
                db.execute(
                    "INSERT INTO users (client, name, role, created_at) VALUES (?, ?, ?, ?)",
                    (client, name, role, _now()),
                )
            except sqlite3.IntegrityError as err:
                raise AccountExistsError("this user exists already") from err
        log.info("user_added", client=client, user=name, role=role)

    def set_client_active(self, name: str, active: bool) -> None:
        """Turning a client off stops all its users. Their documents stay."""
        with self._open() as db:
            _need_client(db, name)
            db.execute("UPDATE clients SET active = ? WHERE name = ?", (active, name))
        log.info("client_changed", client=name, active=active)

    def change_user(
        self, client: str, name: str, role: Role | None = None, active: bool | None = None
    ) -> None:
        """None leaves a value as it is. Turning a user off also cancels their tokens."""
        with self._open() as db:
            changed = db.execute(
                "UPDATE users SET role = coalesce(?, role), active = coalesce(?, active),"
                " token_version = token_version + ? WHERE client = ? AND name = ?",
                (role, active, active is False, client, name),
            )
            _need_change(changed)
        log.info("user_changed", client=client, user=name, role=role, active=active)

    def cancel_tokens(self, client: str, name: str) -> None:
        with self._open() as db:
            changed = db.execute(
                "UPDATE users SET token_version = token_version + 1 WHERE client = ? AND name = ?",
                (client, name),
            )
            _need_change(changed)
        log.info("tokens_cancelled", client=client, user=name)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One connection for each use, because requests run in many threads.

        Saves everything at the end, or nothing after an error.
        """
        try:
            with closing(sqlite3.connect(self._path, timeout=10)) as db, db:
                db.row_factory = _as_dict
                db.execute("PRAGMA foreign_keys = ON")
                yield db
        except sqlite3.Error as err:
            raise StorageError("cannot use the accounts") from err


def open_accounts(settings: Settings) -> Accounts:
    return Accounts(settings.data_dir / "accounts.db")


def _need_client(db: sqlite3.Connection, name: str) -> None:
    if not db.execute("SELECT 1 FROM clients WHERE name = ?", (name,)).fetchone():
        raise UnknownAccountError("there is no such client")


def _need_change(cursor: sqlite3.Cursor) -> None:
    if not cursor.rowcount:
        raise UnknownAccountError("there is no such user")


def _as_dict(cursor: sqlite3.Cursor, row: tuple[object, ...]) -> dict[str, object]:
    return {column[0]: value for column, value in zip(cursor.description, row, strict=True)}


def _now() -> str:
    return datetime.now(UTC).isoformat()
