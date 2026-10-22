"""The monitor's engine: a current summary of every instance, kept up to date
cheaply.

`poll()` rescans the search paths every `rescan_every` seconds (or right away
after `refresh()`), then reads the changes of each instance whose database files
changed since its last read, through one cursor per instance. An idle instance costs
a few `stat` calls; a busy one, only its new rows. Each database is opened, read and
closed inside the poll, so at most one is open at a time.

A summary holds facts only: runs counted by status, the usage reported for their
steps, and when the database was last written. Whether an open run is still going
is not something the database can say (see RunInfo.status), so the engine doesn't.
"""
from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from protonous import ChangeCursor, ProtonousError, RunStatus, Usage, read_changes

from .discovery import Discovery, Instance

RESCAN_EVERY = 10.0  # seconds between searches for new instances


class InstanceSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    instance: Instance
    done: int = 0
    failed: int = 0
    open: int = 0
    usage: Usage = Usage()  # summed over every step read so far
    last_write: datetime | None = None  # the newer of the database and its non-empty WAL
    error: str | None = None  # why the latest read failed; the counts are from before it


class _State:
    """What the engine knows about one instance between polls."""

    def __init__(self) -> None:
        self.files: tuple[tuple[int, int], ...] = ()  # (mtime, size) of the db and its WAL
        self.cursor = ChangeCursor()
        self.statuses: dict[int, RunStatus] = {}
        self.usage = Usage()
        self.error: str | None = None


class Engine:
    def __init__(
        self,
        search_paths: Sequence[Path],
        *,
        rescan_every: float = RESCAN_EVERY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.discovery = Discovery(search_paths)
        self.rescan_every = rescan_every
        self._clock = clock
        self._next_scan: float | None = None  # None: scan on the next poll
        self._instances: list[Instance] = []
        self._states: dict[Path, _State] = {}

    def refresh(self) -> None:
        """Search for new instances on the next poll instead of waiting."""
        self._next_scan = None

    def poll(self) -> list[InstanceSummary]:
        now = self._clock()
        if self._next_scan is None or now >= self._next_scan:
            self._instances = self.discovery.scan()
            found = {i.path for i in self._instances}
            self._states = {p: s for p, s in self._states.items() if p in found}
            self._next_scan = now + self.rescan_every
        return [self._summary(instance) for instance in self._instances]

    def _summary(self, instance: Instance) -> InstanceSummary:
        files = _files(instance.path)
        if files is None:  # gone since the scan; the next scan drops it
            return InstanceSummary(instance=instance, error="database not found")
        stats = files
        state = self._states.setdefault(instance.path, _State())
        if stats != state.files:
            self._read(instance.path, state, stats)
        counts = {status: 0 for status in ("done", "failed", "open")}
        for status in state.statuses.values():
            counts[status] += 1
        return InstanceSummary(
            instance=instance,
            **counts,
            usage=state.usage,
            last_write=_last_write(stats),
            error=state.error,
        )

    def _read(self, path: Path, state: _State, stats: tuple[tuple[int, int], ...]) -> None:
        try:
            changes = read_changes(state.cursor, db=path)
        except (ProtonousError, sqlite3.Error, OSError) as e:
            state.error = f"{type(e).__name__}: {e}"  # files stay unrecorded: retried next poll
            return
        if changes.reset:  # another file at the same path now: start over
            state.statuses.clear()
            state.usage = Usage()
        for run in changes.runs:
            state.statuses[run.id] = run.status
        state.usage = sum((step.usage for step in changes.steps), state.usage)
        state.cursor = changes.cursor
        state.files = stats
        state.error = None


def last_write(path: Path) -> datetime | None:
    """When the database was last written: the newer of the file and its WAL file.
    None if it doesn't exist."""
    stats = _files(path)
    return None if stats is None else _last_write(stats)


def _last_write(stats: tuple[tuple[int, int], ...]) -> datetime:
    (db_mtime, _), (wal_mtime, wal_size) = stats
    # a reader opening an idle database creates an empty WAL file: not a write
    return datetime.fromtimestamp(max(db_mtime, wal_mtime if wal_size else 0) / 1e9, UTC)


def _files(path: Path) -> tuple[tuple[int, int], ...] | None:
    """(mtime, size) of the database and of its WAL file (0, 0 if none)."""
    try:
        db = path.stat()
    except OSError:
        return None
    try:
        wal = path.with_name(path.name + "-wal").stat()
        wal_stat = (wal.st_mtime_ns, wal.st_size)
    except OSError:
        wal_stat = (0, 0)
    return (db.st_mtime_ns, db.st_size), wal_stat
