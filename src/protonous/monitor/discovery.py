"""Finding instances: the trace databases under the monitor's search paths.

A search path is a directory, searched recursively for `*.db` files, or a database
file itself. A candidate is checked by its SQLite header, then opened read-only to
see that its schema is protonous's. Each file is checked once until it changes
(by size or mtime), so a scan that finds nothing new opens nothing; files that
aren't trace databases are remembered and skipped.

An instance is one database, identified by its resolved path, so a database
reached through two overlapping search paths is one instance. It is named after
its place under the search path that found it: `run-0012/protonous.db` is
`run-0012`, `exp1.db` is `exp1`.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from protonous import NotASessionError, TraceFormatError
from protonous.store import DEFAULT_PATH, Store

_SQLITE_HEADER = b"SQLite format 3\x00"


class Instance(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    path: Path  # the database file, resolved
    search_path: Path  # the search path that found it


class Discovery:
    """Scans search paths for instances; keep one around so each file is checked
    only when it changes."""

    def __init__(self, search_paths: Sequence[Path]) -> None:
        self.search_paths = list(search_paths)
        self._checked: dict[Path, tuple[int, int, bool]] = {}  # path -> (mtime, size, is ours)

    def missing(self) -> list[Path]:
        """Search paths that don't exist (right now)."""
        return [p for p in self.search_paths if not p.exists()]

    def scan(self) -> list[Instance]:
        """Every instance under the search paths, by name."""
        found: dict[Path, Instance] = {}
        for search_path in self.search_paths:
            for candidate in _candidates(search_path):
                path = candidate.resolve()
                if path not in found and self._is_trace_db(path):
                    found[path] = Instance(
                        name=_name(path, search_path), path=path, search_path=search_path
                    )
        return sorted(_unique_names(found.values()), key=lambda i: (i.name, str(i.path)))

    def _is_trace_db(self, path: Path) -> bool:
        try:
            stat = path.stat()
        except OSError:
            return False
        key = (stat.st_mtime_ns, stat.st_size)
        known = self._checked.get(path)
        if known is not None and known[:2] == key:
            return known[2]
        verdict = _check(path)
        if verdict is not None:  # None: couldn't tell (busy), so ask again next scan
            self._checked[path] = (*key, verdict)
        return bool(verdict)


def _candidates(search_path: Path) -> Iterator[Path]:
    if search_path.is_file():
        yield search_path
    elif search_path.is_dir():
        yield from (p for p in search_path.rglob("*.db") if p.is_file())


def _check(path: Path) -> bool | None:
    try:
        with path.open("rb") as f:
            if f.read(len(_SQLITE_HEADER)) != _SQLITE_HEADER:
                return False
        Store.open(path, readonly=True).close()
    except (TraceFormatError, NotASessionError):
        return False
    except sqlite3.OperationalError:  # locked mid-creation, say
        return None
    except OSError:
        return None
    return True


def _name(path: Path, search_path: Path) -> str:
    base = search_path.resolve()
    if path != base and path.is_relative_to(base):
        relative = path.relative_to(base)
    else:  # the search path is the database itself
        relative = Path(path.name)
    if relative.name == DEFAULT_PATH:
        parent = relative.parent
        return parent.as_posix() if parent != Path(".") else path.parent.name
    return relative.with_suffix("").as_posix()


def _unique_names(instances: Iterable[Instance]) -> list[Instance]:
    """Instances whose names clash are named by their full path instead."""
    items = list(instances)
    counts: dict[str, int] = {}
    for item in items:
        counts[item.name] = counts.get(item.name, 0) + 1
    return [
        item if counts[item.name] == 1 else item.model_copy(update={"name": str(item.path)})
        for item in items
    ]
