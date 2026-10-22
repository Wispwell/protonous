"""SQLite storage for traces: the schema, the connection rules, and plain row
operations. Nothing here knows protonous types; it stores JSON documents, and
objects addressed by the hash of their content.

    sessions(id TEXT PRIMARY KEY, data)                  one document per session
    runs(id INTEGER PRIMARY KEY, session, data)          ids assigned by SQLite
    steps(id INTEGER PRIMARY KEY, run, idx, data)        UNIQUE (run, idx)
    objects(session, hash, kind, data)                   PRIMARY KEY (session, hash)
    info(key, value)                                     the database's own facts: its id

Only keys and ordering are columns; everything else is JSON text in `data`, readable
with SQLite's JSON functions (`data->>'$.meta.label'`, `json_each`).

Several processes on one machine can share a database (WAL mode), under three rules
this module keeps:
- every write is one short transaction, committed at once, so none outlives the
  call that makes it (and none spans an `await`);
- reads take no transaction that stays open between calls;
- a database whose schema is newer than this code is refused, not misread.
WAL coordinates through shared memory, so every process must run on the same
kernel: a network filesystem, or a bind mount across a VM boundary, is not safe.
A read-only store also works from a directory it can't write (a monitor's read-only
mount), whether or not a writer is connected.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import unicodedata
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from .errors import NotASessionError, SessionExistsError, TraceFormatError

SCHEMA_VERSION = 1
DEFAULT_PATH = "protonous.db"
_BUSY_TIMEOUT = 30.0  # seconds to wait for another process's write
_IN_CHUNK = 500  # hashes per IN (...) query

_SCHEMA = """
CREATE TABLE sessions (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE runs (
    id INTEGER PRIMARY KEY,
    session TEXT NOT NULL REFERENCES sessions(id),
    data TEXT NOT NULL
);
CREATE INDEX runs_session ON runs(session);
CREATE TABLE steps (
    id INTEGER PRIMARY KEY,
    run INTEGER NOT NULL REFERENCES runs(id),
    idx INTEGER NOT NULL,
    data TEXT NOT NULL,
    UNIQUE (run, idx)
);
CREATE TABLE objects (
    session TEXT NOT NULL REFERENCES sessions(id),
    hash TEXT NOT NULL,
    kind TEXT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (session, hash)
);
CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

Document = dict[str, Any]


def dumps(doc: Any) -> str:
    """Canonical JSON: the same document always gives the same text."""
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(kind: str, doc: Any) -> str:
    return hashlib.sha256(f"{kind}\n{dumps(doc)}".encode()).hexdigest()


class Store:
    """One connection to a trace database. Use `open`; close it when done (or use
    it as a context manager)."""

    def __init__(self, conn: sqlite3.Connection, path: Path) -> None:  # use open()
        self._conn = conn
        self.path = path

    @classmethod
    def open(cls, path: str | Path = DEFAULT_PATH, *, readonly: bool = False) -> Store:
        """Open (and, unless `readonly`, create) the database at `path`. A read-only
        store can't write, at the SQLite level."""
        path = Path(path)
        if not readonly:
            conn = sqlite3.connect(path, timeout=_BUSY_TIMEOUT, isolation_level=None)
            return cls._prepared(conn, path, readonly=False)
        if not path.is_file():
            raise NotASessionError(f"{path}: no trace database")
        try:
            return cls._prepared(_connect_readonly(path), path, readonly=True)
        except sqlite3.OperationalError as e:
            # A reader in a directory it can't write (a read-only mount) can't create
            # the -shm file WAL needs. That file exists whenever a writer is
            # connected, so its absence means none is, and the last one left every
            # commit in the main file: safe to read it as immutable.
            if e.sqlite_errorname != "SQLITE_READONLY_DIRECTORY":
                raise
            return cls._prepared(_connect_readonly(path, immutable=True), path, readonly=True)

    @classmethod
    def _prepared(cls, conn: sqlite3.Connection, path: Path, *, readonly: bool) -> Store:
        # searches compare folded text (SQLite's own lower() only folds ASCII)
        conn.create_function("fold", 1, _fold_or_none, deterministic=True)
        store = cls(conn, path)
        try:
            store._prepare(readonly)
        except sqlite3.DatabaseError as e:
            conn.close()
            if e.sqlite_errorname == "SQLITE_NOTADB":
                raise TraceFormatError(f"{path}: not a protonous trace database") from e
            raise
        except BaseException:
            conn.close()
            raise
        return store

    def _prepare(self, readonly: bool) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._check_version(readonly):
            return
        with self._write():
            if self._check_version(readonly):  # another process created it meanwhile
                return
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    self._conn.execute(statement)
            self._conn.execute(
                "INSERT INTO info (key, value) VALUES ('id', ?)", (uuid.uuid4().hex,)
            )
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._enable_wal()

    def _enable_wal(self) -> None:
        """Switch the new database to WAL; the mode stays set in the file. The switch
        needs every other connection idle, and SQLite reports it busy at once instead
        of waiting, so it is retried for up to the busy timeout."""
        deadline = time.monotonic() + _BUSY_TIMEOUT
        while True:
            try:
                self._conn.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as e:
                if e.sqlite_errorname != "SQLITE_BUSY" or time.monotonic() > deadline:
                    raise
                time.sleep(0.01)

    def _check_version(self, readonly: bool) -> bool:
        """True if the schema is ours and current, False if the file is empty and
        may be set up; raises otherwise."""
        # one statement, so both come from the same snapshot even while another
        # process is creating the schema
        version, has_tables = self._conn.execute(
            "SELECT (SELECT user_version FROM pragma_user_version),"
            " (SELECT count(*) FROM sqlite_master)"
        ).fetchone()
        if version > SCHEMA_VERSION:
            raise TraceFormatError(
                f"{self.path}: schema v{version} is newer than this protonous (v{SCHEMA_VERSION})"
            )
        if version == SCHEMA_VERSION:
            return True
        if readonly or has_tables:
            raise TraceFormatError(f"{self.path}: not a protonous trace database")
        return False

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- writes: each call is one transaction ---------------------------------------

    def add_session(self, session_id: str, data: Document) -> None:
        try:
            with self._write():
                self._conn.execute(
                    "INSERT INTO sessions (id, data) VALUES (?, ?)", (session_id, dumps(data))
                )
        except sqlite3.IntegrityError as e:
            raise SessionExistsError(f"session {session_id!r} already exists") from e

    def add_run(self, session_id: str, data: Document) -> int:
        with self._write():
            cursor = self._conn.execute(
                "INSERT INTO runs (session, data) VALUES (?, ?)", (session_id, dumps(data))
            )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def update_run(self, run_id: int, fields: Document) -> None:
        """Merge `fields` into the run's document (top-level keys replaced)."""
        with self._write():
            self._conn.execute(
                "UPDATE runs SET data = json_patch(data, ?) WHERE id = ?", (dumps(fields), run_id)
            )

    def add_step(
        self,
        session_id: str,
        run_id: int,
        idx: int,
        data: Document,
        objects: Mapping[str, tuple[str, Any]],
    ) -> int:
        """The step's document and the objects it refers to (hash -> (kind, doc)),
        together. Objects the session already has are left as they are."""
        with self._write():
            self._conn.executemany(
                "INSERT OR IGNORE INTO objects (session, hash, kind, data) VALUES (?, ?, ?, ?)",
                [(session_id, h, kind, dumps(doc)) for h, (kind, doc) in objects.items()],
            )
            cursor = self._conn.execute(
                "INSERT INTO steps (run, idx, data) VALUES (?, ?, ?)", (run_id, idx, dumps(data))
            )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def _write(self) -> _Transaction:
        return _Transaction(self._conn, "BEGIN IMMEDIATE")

    # -- reads ------------------------------------------------------------------------

    def reading(self) -> _Transaction:
        """A read transaction for the `with` block: every read inside it sees the same
        snapshot. It ends with the block; don't hold it across waits."""
        return _Transaction(self._conn, "BEGIN")

    @property
    def id(self) -> str:
        """A random id given to the database when it was created: a file replaced by
        another at the same path has a different one."""
        try:
            row = self._conn.execute("SELECT value FROM info WHERE key = 'id'").fetchone()
        except sqlite3.OperationalError:  # no info table
            row = None
        if row is None:
            raise TraceFormatError(
                f"{self.path}: no database id (written by a pre-release protonous; recreate it)"
            )
        return str(row[0])

    def counts(self) -> dict[str, int]:
        """Rows per table: sessions, runs, steps, objects (one snapshot)."""
        row = self._conn.execute(
            "SELECT (SELECT count(*) FROM sessions), (SELECT count(*) FROM runs),"
            " (SELECT count(*) FROM steps), (SELECT count(*) FROM objects)"
        ).fetchone()
        return dict(zip(("sessions", "runs", "steps", "objects"), row, strict=True))

    def sessions(self) -> list[tuple[str, Document]]:
        """(id, document) of every session, in the order they were created."""
        rows = self._conn.execute("SELECT id, data FROM sessions ORDER BY rowid")
        return [(session_id, _load(data)) for session_id, data in rows]

    def session(self, session_id: str) -> Document | None:
        row = self._conn.execute(
            "SELECT data FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return None if row is None else _load(row[0])

    def runs(self, session_id: str) -> list[tuple[int, Document]]:
        """The session's runs as (run id, document), in the order they started."""
        rows = self._conn.execute(
            "SELECT id, data FROM runs WHERE session = ? ORDER BY id", (session_id,)
        )
        return [(run_id, _load(data)) for run_id, data in rows]

    def runs_after(self, run_id: int) -> list[tuple[int, str, Document]]:
        """(id, session, document) of every run with an id above `run_id`, in order."""
        rows = self._conn.execute(
            "SELECT id, session, data FROM runs WHERE id > ? ORDER BY id", (run_id,)
        )
        return [(i, session, _load(data)) for i, session, data in rows]

    def runs_by_id(self, run_ids: Iterable[int]) -> list[tuple[int, str, Document]]:
        """(id, session, document) of the given runs that exist, in id order."""
        wanted = list(dict.fromkeys(run_ids))
        found: list[tuple[int, str, Document]] = []
        for start in range(0, len(wanted), _IN_CHUNK):
            chunk = wanted[start : start + _IN_CHUNK]
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"SELECT id, session, data FROM runs WHERE id IN ({marks})", chunk
            )
            found.extend((i, session, _load(data)) for i, session, data in rows)
        return sorted(found, key=lambda row: row[0])

    def steps_after(self, step_id: int) -> list[tuple[int, int, str, Document]]:
        """(id, run, session, document) of every step with an id above `step_id`, in
        the order they were written."""
        rows = self._conn.execute(
            "SELECT s.id, s.run, r.session, s.data FROM steps s JOIN runs r ON r.id = s.run"
            " WHERE s.id > ? ORDER BY s.id",
            (step_id,),
        )
        return [(i, run, session, _load(data)) for i, run, session, data in rows]

    def find_objects(self, kind: str, text: str) -> list[tuple[str, str, Document]]:
        """(session, hash, document) of every object of `kind` with a string value
        (at any depth, keys excluded) containing `text`, compared after `fold`."""
        rows = self._conn.execute(
            "SELECT o.session, o.hash, o.data FROM objects o WHERE o.kind = ? AND EXISTS"
            " (SELECT 1 FROM json_tree(o.data) t"
            "  WHERE t.type = 'text' AND instr(fold(t.atom), ?))",
            (kind, fold(text)),
        )
        return [(session, h, _load(data)) for session, h, data in rows]

    def references(self, session_id: str, hashes: Iterable[str]) -> list[tuple[int, str, str]]:
        """(run, path, hash) for every place a step of the session refers to one of
        the hashes; `path` is where in the step document, like `$.assistant` or
        `$.request.messages[2]`."""
        wanted = list(dict.fromkeys(hashes))
        found: list[tuple[int, str, str]] = []
        for start in range(0, len(wanted), _IN_CHUNK):
            chunk = wanted[start : start + _IN_CHUNK]
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                "SELECT s.run, t.fullkey, t.atom FROM steps s JOIN runs r ON r.id = s.run,"
                f" json_tree(s.data) t WHERE r.session = ? AND t.atom IN ({marks})",
                (session_id, *chunk),
            )
            found.extend((run, path, h) for run, path, h in rows)
        return found

    def steps(self, run_id: int) -> list[Document]:
        """The run's step documents, in order."""
        rows = self._conn.execute("SELECT data FROM steps WHERE run = ? ORDER BY idx", (run_id,))
        return [_load(data) for (data,) in rows]

    def objects(self, session_id: str, hashes: Iterable[str]) -> dict[str, tuple[str, Any]]:
        """hash -> (kind, doc) for the given hashes the session has."""
        wanted = list(dict.fromkeys(hashes))
        found: dict[str, tuple[str, Any]] = {}
        for start in range(0, len(wanted), _IN_CHUNK):
            chunk = wanted[start : start + _IN_CHUNK]
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"SELECT hash, kind, data FROM objects WHERE session = ? AND hash IN ({marks})",
                (session_id, *chunk),
            )
            found.update((h, (kind, _load(data))) for h, kind, data in rows)
        return found


class _Transaction:
    """BEGIN ... COMMIT, or ROLLBACK if the block raises. Writes use BEGIN IMMEDIATE,
    which takes the write lock up front, so a write never fails halfway on a busy
    lock."""

    def __init__(self, conn: sqlite3.Connection, begin: str) -> None:
        self._conn = conn
        self._begin = begin

    def __enter__(self) -> None:
        self._conn.execute(self._begin)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._conn.execute("COMMIT" if exc_type is None else "ROLLBACK")


def _connect_readonly(path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    uri = f"{path.resolve().as_uri()}?mode=ro{'&immutable=1' if immutable else ''}"
    return sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT, isolation_level=None)


def fold(text: str) -> str:
    """Text as searches compare it: case-folded, accents dropped, and the dotless ı
    as i, so `istanbul` finds `İSTANBUL` and `sehir` finds `şehir`."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c)).replace("ı", "i")


def _fold_or_none(text: str | None) -> str | None:
    return None if text is None else fold(text)


def _load(text: str) -> Any:
    return json.loads(text)
