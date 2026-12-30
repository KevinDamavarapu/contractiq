"""Users and the hashes of their API keys, in a SQLite file."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from app.auth.api_keys import generate_api_key, hash_api_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    key_hash TEXT NOT NULL UNIQUE
)
"""

ACCESS_SCHEMA = """
CREATE TABLE IF NOT EXISTS document_access (
    user_id INTEGER NOT NULL REFERENCES users (id),
    doc_id TEXT NOT NULL,
    PRIMARY KEY (user_id, doc_id)
)
"""


@dataclass(frozen=True)
class User:
    id: int
    name: str


class UserStore:
    """Creates users and finds them by API key."""

    def __init__(self, path: str) -> None:
        self._path = path
        with self._connect() as connection:
            connection.execute(SCHEMA)
            connection.execute(ACCESS_SCHEMA)

    def create_user(self, name: str) -> str:
        """Add a user and return their API key, which can't be recovered later."""
        key = generate_api_key()
        with self._connect() as connection:
            try:
                connection.execute(
                    "INSERT INTO users (name, key_hash) VALUES (?, ?)", (name, hash_api_key(key))
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"User {name!r} already exists") from exc
        return key

    def find_by_key(self, key: str) -> User | None:
        """Return the user this key belongs to, or None if the key is unknown."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, name FROM users WHERE key_hash = ?", (hash_api_key(key),)
            ).fetchone()
        return User(id=row[0], name=row[1]) if row else None

    def find_by_name(self, name: str) -> User | None:
        """Return the user with this name, or None if there is none."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, name FROM users WHERE name = ?", (name,)
            ).fetchone()
        return User(id=row[0], name=row[1]) if row else None

    def grant_access(self, user_id: int, doc_id: str) -> None:
        """Let a user query a document. Granting it twice changes nothing."""
        with self._connect() as connection:
            try:
                connection.execute(
                    "INSERT OR IGNORE INTO document_access (user_id, doc_id) VALUES (?, ?)",
                    (user_id, doc_id),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"No user with id {user_id}") from exc

    def can_access(self, user_id: int, doc_id: str) -> bool:
        """Whether this user may query this document."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM document_access WHERE user_id = ? AND doc_id = ?",
                (user_id, doc_id),
            ).fetchone()
        return row is not None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit if all went well, and always close it."""
        connection = sqlite3.connect(self._path)
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()
