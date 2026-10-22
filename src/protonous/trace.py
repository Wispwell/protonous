"""Sessions and run traces, kept in a trace database (`store.py` holds the storage).

A session groups runs; a run is one pass of the caller's agent loop (however it's
written), recorded by a Tracer. Each step is taken apart into the objects it is made
of: its request's messages, config and tool specs, the reply, and the tool results.
Each object is stored once per session, under the hash of its content, and the step
keeps only the hashes. A window that grows by two messages per step costs two
messages per step, and a system prompt shared by every run is stored once.

    session   {"created", "meta"}
    run       {"meta", "started"}, then {"ended", "stop_reason"} from end(),
              or {"ended", "error": {"type", "message", "traceback"}} from recording()
    step      {"request": {"messages": [h, ...], "config": h, "tools": [h, ...]},
               "assistant": h, "tool_results": [h, ...]}

Every write is committed before the call returns, so a crash loses nothing. A run
with neither a stop reason nor an error is still running, or was killed outright.
"""
from __future__ import annotations

import traceback
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict
from pydantic_core import to_jsonable_python

from .client import OpenrouterConfig
from .context import Message, ToolSpec, Usage
from .errors import NotASessionError, TraceFormatError
from .model import Request, Step
from .normalizers import normalize_in
from .store import DEFAULT_PATH, Document, Store, content_hash, dumps, fold

MESSAGE, CONFIG, TOOL = "message", "config", "tool"  # object kinds


class RunError(BaseModel):
    type: str  # exception type name, e.g. "ProviderError", "KeyboardInterrupt"
    message: str
    traceback: str


class RequestDelta(BaseModel):
    """How a step's request differs from what the model had already seen: the
    previous request, then the previous step's reply and tool results. A loop that
    only appends each step to its history has empty deltas after the first step, so
    what shows up is what the loop changed itself: an evicted turn, a refreshed state
    message, another config or toolset. The first step's delta is its whole request.

    Messages are compared as the model sees them, which is what gets sent to the
    provider: a message rebuilt with the same text (a new timestamp, say) is no
    change, and the same text sent twice counts twice."""

    model_config = ConfigDict(frozen=True)

    added: tuple[Message, ...] = ()  # in request order
    removed: tuple[Message, ...] = ()  # in the order the model had seen them
    config: OpenrouterConfig | None = None  # the step's config, if it changed
    tools: tuple[ToolSpec, ...] | None = None  # the step's tool specs, if they changed

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed) and self.config is None and self.tools is None


def request_delta(step: Step, previous: Step | None = None) -> RequestDelta:
    """`step`'s request against what `previous` (the step before it in the run) left
    the model having seen. Without `previous`, everything is new."""
    request = step.request
    if previous is None:
        return RequestDelta(added=request.messages, config=request.config, tools=request.tools)
    seen = (*previous.request.messages, *previous.messages)
    left = Counter(_message_key(m) for m in seen)
    added = []
    for message in request.messages:
        key = _message_key(message)
        if left[key]:
            left[key] -= 1
        else:
            added.append(message)
    removed = []
    for message in seen:
        key = _message_key(message)
        if left[key]:
            left[key] -= 1
            removed.append(message)
    before = previous.request
    return RequestDelta(
        added=tuple(added),
        removed=tuple(removed),
        config=None if request.config == before.config else request.config,
        tools=None if request.tools == before.tools else request.tools,
    )


def _message_key(message: Message) -> str:
    return dumps(normalize_in([message]))


RunStatus = Literal["done", "failed", "open"]


class RunInfo(BaseModel):
    """A run without its steps: what it is and where it stands."""

    id: int
    session: str
    meta: dict[str, Any]
    started: datetime
    ended: datetime | None  # None: still running, or killed
    stop_reason: str | None  # what tracer.end got
    error: RunError | None  # set if the run raised inside tracer.recording()

    @property
    def status(self) -> RunStatus:
        """`failed` if it raised inside recording(), `done` if tracer.end was called,
        `open` otherwise: still running, or killed. The database can't tell those two
        apart, so it doesn't try."""
        if self.error is not None:
            return "failed"
        return "done" if self.stop_reason is not None else "open"


class Trace(RunInfo):
    steps: list[Step]

    @property
    def usage(self) -> Usage:
        """Summed over the recorded steps (a failed run's partial reply isn't one)."""
        return sum((step.usage for step in self.steps), Usage())

    @property
    def deltas(self) -> list[RequestDelta]:
        """Each step's request against the one before (see RequestDelta)."""
        return [
            request_delta(step, self.steps[i - 1] if i else None)
            for i, step in enumerate(self.steps)
        ]


class SessionInfo(BaseModel):
    """A session without its runs."""

    id: str
    created: datetime
    meta: dict[str, Any]


class SessionTrace(SessionInfo):
    runs: dict[int, Trace]  # by run id, in the order they started

    @property
    def usage(self) -> Usage:
        """Summed over every run in the session."""
        return sum((trace.usage for trace in self.runs.values()), Usage())


class Session:
    """Runs that belong together, in a trace database. Use `create` to start one and
    `open` to add runs to an existing one; `close` it when done, or use `with`."""

    def __init__(self, store: Store, session_id: str) -> None:  # use create() / open()
        self._store = store
        self.id = session_id

    @classmethod
    def create(
        cls,
        session_id: str,
        meta: Mapping[str, Any] | None = None,
        *,
        db: str | Path = DEFAULT_PATH,
    ) -> Session:
        """Start a new session in `db` (created if missing). Fails with
        SessionExistsError if the id is taken. `meta` is anything JSON-serializable,
        Pydantic models included."""
        store = Store.open(db)
        try:
            store.add_session(session_id, {"created": _now(), "meta": _json(meta or {})})
        except BaseException:
            store.close()
            raise
        return cls(store, session_id)

    @classmethod
    def open(cls, session_id: str, *, db: str | Path = DEFAULT_PATH) -> Session:
        """Open an existing session to add runs. Fails with NotASessionError if `db`
        doesn't exist or has no such session."""
        if not Path(db).is_file():
            raise NotASessionError(f"{db}: no trace database")
        store = Store.open(db)
        if store.session(session_id) is None:
            store.close()
            raise NotASessionError(f"{db}: no session {session_id!r}")
        return cls(store, session_id)

    def tracer(self, meta: Mapping[str, Any] | None = None) -> Tracer:
        """A Tracer for a new run. Run ids are assigned by the database, so runs
        started in parallel (by this process or others) never collide."""
        return Tracer(self._store, self.id, meta)

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class Tracer:
    """Records one run; made by `session.tracer()`. `meta` is anything
    JSON-serializable (Pydantic models included)."""

    def __init__(self, store: Store, session_id: str, meta: Mapping[str, Any] | None) -> None:
        self._store = store
        self.session = session_id
        self._index = 0
        self.id = store.add_run(session_id, {"meta": _json(meta or {}), "started": _now()})

    def step(self, step: Step) -> None:
        objects: dict[str, tuple[str, Any]] = {}

        def put(kind: str, obj: BaseModel) -> str:
            doc = _json(obj)
            h = content_hash(kind, doc)
            objects[h] = (kind, doc)
            return h

        request = step.request
        data = {
            "request": {
                "messages": [put(MESSAGE, m) for m in request.messages],
                "config": put(CONFIG, request.config),
                "tools": [put(TOOL, t) for t in request.tools],
            },
            "assistant": put(MESSAGE, step.assistant),
            "tool_results": [put(MESSAGE, m) for m in step.tool_results],
        }
        self._store.add_step(self.session, self.id, self._index, data, objects)
        self._index += 1

    def end(self, stop_reason: str) -> None:
        """Mark the run finished, for whatever reason the caller's loop stopped."""
        self._store.update_run(self.id, {"ended": _now(), "stop_reason": stop_reason})

    @contextmanager
    def recording(self) -> Iterator[None]:
        """protonous's one exception handler. Anything that escapes the block
        (including Ctrl-C and cancellation) is recorded, then re-raised unchanged."""
        try:
            yield
        except BaseException as e:
            self.error(e)
            raise

    def error(self, exc: BaseException) -> None:
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": "".join(traceback.format_exception(exc)),
        }
        self._store.update_run(self.id, {"ended": _now(), "error": error})


def load_session(session_id: str, *, db: str | Path = DEFAULT_PATH) -> SessionTrace:
    """A session with all its runs, read from one consistent snapshot. The database
    is opened read-only."""
    with Store.open(db, readonly=True) as store, store.reading():
        doc = store.session(session_id)
        if doc is None:
            raise NotASessionError(f"{db}: no session {session_id!r}")
        objects = _Objects(store, session_id)
        runs = {
            run_id: _trace(store, objects, session_id, run_id, run_doc)
            for run_id, run_doc in store.runs(session_id)
        }
    return SessionTrace(id=session_id, created=doc["created"], meta=doc["meta"], runs=runs)


def search_runs(text: str, *, db: str | Path = DEFAULT_PATH) -> set[int]:
    """The runs whose messages contain `text` (compared after store.fold: case and
    accents ignored): replies
    and their reasoning and tool calls, tool results, and user messages. System
    messages don't count, so a shared system prompt doesn't match every run. A reply
    or tool result counts for the run whose step produced it; a user message, for
    every run that sent it. Read-only."""
    needle = fold(text)
    if not needle:
        return set()
    with Store.open(db, readonly=True) as store, store.reading():
        hits: dict[str, dict[str, str]] = {}  # session -> hash -> role
        for session, h, doc in store.find_objects(MESSAGE, needle):
            if doc.get("role") != "system" and needle in _searchable(doc):
                hits.setdefault(session, {})[h] = doc["role"]
        runs = set()
        for session, roles in hits.items():
            for run, quoted, h in store.references(session, roles):
                path = quoted.replace('"', "")  # SQLite quotes some keys: $."tool_results"[1]
                produced = path == "$.assistant" or path.startswith("$.tool_results[")
                sent = path.startswith("$.request.messages[") and roles[h] == "user"
                if produced or sent:
                    runs.add(run)
    return runs


def _searchable(doc: Document) -> str:
    """The text of a stored message that search looks at, folded."""
    parts = [doc.get("content") or "", doc.get("reasoning") or ""]
    for call in doc.get("tool_calls") or ():
        parts += [call.get("function_name") or "", call.get("function_arguments") or ""]
    return fold("\n".join(parts))


def load_sessions(*, db: str | Path = DEFAULT_PATH) -> list[SessionInfo]:
    """Every session in the database, without their runs, in the order they were
    created. Read-only."""
    with Store.open(db, readonly=True) as store:
        rows = store.sessions()
    return [SessionInfo(id=i, created=doc["created"], meta=doc["meta"]) for i, doc in rows]


def load_run(run_id: int, *, db: str | Path = DEFAULT_PATH) -> Trace:
    """One run with all its steps, read from one consistent snapshot. Read-only."""
    with Store.open(db, readonly=True) as store, store.reading():
        rows = store.runs_by_id([run_id])
        if not rows:
            raise TraceFormatError(f"{db}: no run {run_id}")
        _, session_id, doc = rows[0]
        return _trace(store, _Objects(store, session_id), session_id, run_id, doc)


def _trace(
    store: Store, objects: _Objects, session_id: str, run_id: int, doc: Document
) -> Trace:
    step_docs = store.steps(run_id)
    objects.fetch(h for step in step_docs for h in _hashes(step))
    info = _run_info(run_id, session_id, doc)
    return Trace(**dict(info), steps=[objects.step(step) for step in step_docs])


def _run_info(run_id: int, session_id: str, doc: Document) -> RunInfo:
    return RunInfo(
        id=run_id,
        session=session_id,
        meta=doc["meta"],
        started=doc["started"],
        ended=doc.get("ended"),
        stop_reason=doc.get("stop_reason"),
        error=doc.get("error"),
    )


class StepSummary(BaseModel):
    """A step reduced to what a monitor shows of it without loading it."""

    model_config = ConfigDict(frozen=True)

    id: int  # the step's id in the database: the order steps were written
    run: int
    model: str  # the config's model id
    usage: Usage  # the reply's provider-reported usage
    at: datetime  # when the reply was assembled
    tools: tuple[str, ...] = ()  # the tools the reply called, in order


class ChangeCursor(BaseModel):
    """Where read_changes left off in one database. Start from `ChangeCursor()`."""

    model_config = ConfigDict(frozen=True)

    database: str | None = None  # the database's id (Store.id)
    run: int = 0  # the highest run id read
    step: int = 0  # the highest step id read
    open: tuple[int, ...] = ()  # runs that were open: read again next time


class Changes(BaseModel):
    model_config = ConfigDict(frozen=True)

    runs: tuple[RunInfo, ...]  # new runs, and the current state of runs that were open
    steps: tuple[StepSummary, ...]  # steps written since the cursor, in order
    cursor: ChangeCursor  # pass it to the next read_changes
    reset: bool = False  # the cursor was from another database: this reads everything


def read_changes(
    cursor: ChangeCursor | None = None, *, db: str | Path = DEFAULT_PATH
) -> Changes:
    """What changed in a database since `cursor`, across all its sessions: for
    watching databases without loading them whole. Reads one consistent snapshot
    from a read-only connection, and only rows past the cursor (plus the runs that
    were still open). A cursor from another database (the file was replaced) is
    ignored, and `reset` says so."""
    cursor = cursor or ChangeCursor()
    with Store.open(db, readonly=True) as store, store.reading():
        database = store.id
        reset = cursor.database is not None and cursor.database != database
        if reset or cursor.database is None:
            cursor = ChangeCursor(database=database)
        run_rows = [*store.runs_by_id(cursor.open), *store.runs_after(cursor.run)]
        step_rows = store.steps_after(cursor.step)
        wanted: dict[str, list[str]] = {}
        for _, _, session, doc in step_rows:
            wanted.setdefault(session, []).extend((doc["assistant"], doc["request"]["config"]))
        found = {
            (session, h): obj
            for session, hashes in wanted.items()
            for h, (_, obj) in store.objects(session, hashes).items()
        }
    runs = tuple(_run_info(i, session, doc) for i, session, doc in run_rows)
    steps = []
    for step_id, run_id, session, doc in step_rows:
        reply = found.get((session, doc["assistant"]))
        config = found.get((session, doc["request"]["config"]))
        if reply is None or config is None:
            raise TraceFormatError(f"step {step_id}: missing objects")
        steps.append(
            StepSummary(
                id=step_id,
                run=run_id,
                model=config["model"],
                usage=Usage.model_validate(reply.get("usage") or {}),
                at=reply["timestamp"],
                tools=tuple(call["function_name"] for call in reply.get("tool_calls") or ()),
            )
        )
    return Changes(
        runs=runs,
        steps=tuple(steps),
        reset=reset,
        cursor=ChangeCursor(
            database=database,
            run=max((cursor.run, *(r.id for r in runs))),
            step=steps[-1].id if steps else cursor.step,
            open=tuple(r.id for r in runs if r.status == "open"),
        ),
    )


def _hashes(step: Document) -> Iterator[str]:
    request = step["request"]
    yield from request["messages"]
    yield request["config"]
    yield from request["tools"]
    yield step["assistant"]
    yield from step["tool_results"]


class _Objects:
    """A session's objects, fetched as runs need them and parsed once each, so steps
    that share a message share one Message."""

    def __init__(self, store: Store, session_id: str) -> None:
        self._store = store
        self._session = session_id
        self._docs: dict[str, tuple[str, Any]] = {}
        self._parsed: dict[str, BaseModel] = {}

    def fetch(self, hashes: Iterable[str]) -> None:
        missing = [h for h in hashes if h not in self._docs]
        self._docs.update(self._store.objects(self._session, missing))

    def step(self, doc: Document) -> Step:
        request = doc["request"]
        return Step(
            request=Request(
                messages=tuple(self._get(h, Message) for h in request["messages"]),
                config=self._get(request["config"], OpenrouterConfig),
                tools=tuple(self._get(h, ToolSpec) for h in request["tools"]),
            ),
            assistant=self._get(doc["assistant"], Message),
            tool_results=tuple(self._get(h, Message) for h in doc["tool_results"]),
        )

    def _get[M: BaseModel](self, h: str, cls: type[M]) -> M:
        if h not in self._parsed:
            if h not in self._docs:
                raise TraceFormatError(f"session {self._session!r}: missing object {h}")
            self._parsed[h] = cls.model_validate(self._docs[h][1])
        parsed = self._parsed[h]
        assert isinstance(parsed, cls)
        return parsed


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _json(value: Any) -> Any:
    return to_jsonable_python(value)
