"""The clients and users who may log in, how much each client may use, and who did what.

Kept in SQLite, because Qdrant only stores documents. All SQL is in this file, so another
database would change only this file.
"""

import json
import math
import sqlite3
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from docmind.config import Settings
from docmind.domain import Role
from docmind.errors import (
    AccountExistsError,
    StorageError,
    TooManyQuestionsError,
    UnknownAccountError,
)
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
-- Limits an admin gave to one client. NULL means the default from the settings.
CREATE TABLE IF NOT EXISTS client_limits (
    client TEXT PRIMARY KEY REFERENCES clients (name),
    questions_per_minute INTEGER,
    questions_per_day INTEGER,
    documents INTEGER
) STRICT;
-- When each question of the last day was asked, never what it was.
CREATE TABLE IF NOT EXISTS questions (
    client TEXT NOT NULL REFERENCES clients (name),
    asked_at REAL NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS questions_by_time ON questions (client, asked_at);
CREATE TABLE IF NOT EXISTS record (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    client TEXT NOT NULL,
    user TEXT NOT NULL,
    role TEXT,
    action TEXT NOT NULL,
    target TEXT,
    -- JSON. Names and settings only, never a question, an answer, document text or a token.
    details TEXT NOT NULL DEFAULT '{}',
    -- Of the HTTP reply. NULL until the action has finished.
    status INTEGER,
    track_id TEXT
) STRICT;
CREATE INDEX IF NOT EXISTS record_by_time ON record (at);
"""


_MINUTE_S = 60
_DAY_S = 24 * 60 * 60
_MAX_TARGET_CHARS = 300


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


class Limits(_Row):
    questions_per_minute: int = Field(default=10, ge=1)
    questions_per_day: int = Field(default=200, ge=1)
    documents: int = Field(default=100, ge=1)


class RecordedAction(_Row):
    id: int
    at: AwareDatetime
    client: str
    user: str
    # None for the terminal.
    role: Role | None
    action: str
    target: str | None
    details: dict[str, Any]
    status: int | None
    track_id: str | None


class RecordLine:
    """An action that has been recorded, and is about to happen or happening."""

    def __init__(self, accounts: "Accounts", line_id: int) -> None:
        self._accounts = accounts
        self._id = line_id

    def describe(self, target: str | None = None, **details: object) -> None:
        """Saved at once, so call it before the action. Names and settings only, never text."""
        self._accounts.describe_action(self._id, target, details)

    def finish(self, status: int) -> None:
        self._accounts.finish_action(self._id, status)


class Accounts:
    def __init__(
        self,
        path: Path,
        defaults: Limits | None = None,
        clock: Callable[[], float] = time.time,
        record_days: int = 90,
    ) -> None:
        self._path = path
        self._defaults = defaults or Limits()
        self._clock = clock
        self._record_days = record_days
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

    def limits(self, client: str) -> Limits:
        with self._open() as db:
            _need_client(db, client)
            return self._limits(db, client)

    def change_limits(self, client: str, changes: Mapping[str, int | None]) -> None:
        """Takes field names of `Limits`. None goes back to the default."""
        if unknown := changes.keys() - Limits.model_fields.keys():
            raise ValueError(f"unknown limits: {sorted(unknown)}")
        with self._open() as db:
            _need_client(db, client)
            # Locks the database now, so that two changes at once are both kept.
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR REPLACE INTO client_limits"
                " (client, questions_per_minute, questions_per_day, documents)"
                " VALUES (:client, :questions_per_minute, :questions_per_day, :documents)",
                {
                    **dict.fromkeys(Limits.model_fields),
                    **_own_limits(db, client),
                    **changes,
                    "client": client,
                },
            )
        log.info("limits_changed", client=client, **changes)

    def count_question(self, client: str) -> None:
        """Raises TooManyQuestionsError, and counts nothing, if the client is at a limit."""
        now = self._clock()
        with self._open() as db:
            # Locks the database now, so that two questions at once cannot both take the last place.
            db.execute("BEGIN IMMEDIATE")
            limits = self._limits(db, client)
            db.execute(
                "DELETE FROM questions WHERE client = ? AND asked_at <= ?", (client, now - _DAY_S)
            )
            for period, limit, name in (
                # The day first, because its wait is the longer one.
                (_DAY_S, limits.questions_per_day, "24 hours"),
                (_MINUTE_S, limits.questions_per_minute, "minute"),
            ):
                # There is room again once this one is older than the period.
                blocking = db.execute(
                    "SELECT asked_at FROM questions WHERE client = ? AND asked_at > ?"
                    " ORDER BY asked_at DESC LIMIT 1 OFFSET ?",
                    (client, now - period, limit - 1),
                ).fetchone()
                if blocking:
                    raise TooManyQuestionsError(
                        f"your organization may ask {limit} questions per {name}, try again later",
                        max(1, math.ceil(blocking["asked_at"] + period - now)),
                    )
            db.execute("INSERT INTO questions (client, asked_at) VALUES (?, ?)", (client, now))

    def questions_asked(self, client: str) -> tuple[int, int]:
        """In the last minute, and in the last 24 hours."""
        now = self._clock()
        with self._open() as db:
            minute, day = (
                db.execute(
                    "SELECT count(*) AS asked FROM questions WHERE client = ? AND asked_at > ?",
                    (client, now - period),
                ).fetchone()["asked"]
                for period in (_MINUTE_S, _DAY_S)
            )
        return minute, day

    def start_action(
        self,
        client: str,
        user: str,
        role: Role | None,
        action: str,
        target: str | None = None,
        track_id: str | None = None,
    ) -> RecordLine:
        """Call this before the action, so that nothing happens without a line."""
        now = self._clock()
        with self._open() as db:
            db.execute("DELETE FROM record WHERE at <= ?", (now - self._record_days * _DAY_S,))
            line_id = db.execute(
                "INSERT INTO record (at, client, user, role, action, target, track_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (now, client, user, role, action, _short(target), track_id),
            ).lastrowid
        if line_id is None:
            raise StorageError("cannot use the accounts")
        return RecordLine(self, line_id)

    def describe_action(
        self, line_id: int, target: str | None, details: Mapping[str, object]
    ) -> None:
        with self._open() as db:
            db.execute(
                "UPDATE record SET target = coalesce(?, target), details = ? WHERE id = ?",
                (_short(target), json.dumps(details), line_id),
            )

    def finish_action(self, line_id: int, status: int) -> None:
        with self._open() as db:
            db.execute("UPDATE record SET status = ? WHERE id = ?", (status, line_id))

    def recorded(
        self,
        limit: int,
        client: str | None = None,
        user: str | None = None,
        action: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        before: int | None = None,
    ) -> list[RecordedAction]:
        """Newest first. `before` is the id of the last one already seen."""
        with self._open() as db:
            rows = db.execute(
                "SELECT * FROM record WHERE (:client IS NULL OR client = :client)"
                " AND (:user IS NULL OR user = :user)"
                " AND (:action IS NULL OR action = :action)"
                " AND (:since IS NULL OR at >= :since) AND (:until IS NULL OR at <= :until)"
                " AND (:before IS NULL OR id < :before) ORDER BY id DESC LIMIT :limit",
                {
                    "client": client,
                    "user": user,
                    "action": action,
                    "since": since.timestamp() if since else None,
                    "until": until.timestamp() if until else None,
                    "before": before,
                    "limit": limit,
                },
            ).fetchall()
        return [RecordedAction(**{**row, "details": json.loads(row["details"])}) for row in rows]

    def _limits(self, db: sqlite3.Connection, client: str) -> Limits:
        return self._defaults.model_copy(update=_own_limits(db, client))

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
    defaults = Limits(
        questions_per_minute=settings.questions_per_minute,
        questions_per_day=settings.questions_per_day,
        documents=settings.max_documents,
    )
    path = settings.data_dir / "accounts.db"
    return Accounts(path, defaults, record_days=settings.record_days)


def _need_client(db: sqlite3.Connection, name: str) -> None:
    if not db.execute("SELECT 1 FROM clients WHERE name = ?", (name,)).fetchone():
        raise UnknownAccountError("there is no such client")


def _own_limits(db: sqlite3.Connection, client: str) -> dict[str, int]:
    """Only the limits an admin gave to this client."""
    row = db.execute(
        "SELECT questions_per_minute, questions_per_day, documents FROM client_limits"
        " WHERE client = ?",
        (client,),
    ).fetchone()
    return {name: value for name, value in (row or {}).items() if value is not None}


def _short(target: str | None) -> str | None:
    return target[:_MAX_TARGET_CHARS] if target else None


def _need_change(cursor: sqlite3.Cursor) -> None:
    if not cursor.rowcount:
        raise UnknownAccountError("there is no such user")


def _as_dict(cursor: sqlite3.Cursor, row: tuple[object, ...]) -> dict[str, object]:
    return {column[0]: value for column, value in zip(cursor.description, row, strict=True)}


def _now() -> str:
    return datetime.now(UTC).isoformat()
