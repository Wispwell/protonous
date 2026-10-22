# Sessions and traces

A session groups runs; a run is one pass of your agent loop, recorded by a `Tracer`.
Everything goes into one SQLite file, `protonous.db` in the working directory by
default.

```python
with Session.create("exp-1", {"condition": "a"}) as session:   # db="protonous.db"
    tracer = session.tracer(meta={"seed": 3})
    with tracer.recording():
        ...                                # tracer.step(step) for every step
        tracer.end("done")                 # any stop reason your loop uses

with Session.open("exp-1") as session:     # later: add more runs
    ...
```

- `Session.create(session_id, meta=None, *, db=...)` starts a session, creating the
  database if needed. Fails with `SessionExistsError` if the id is taken.
- `Session.open(session_id, *, db=...)` opens an existing session. Fails with
  `NotASessionError` if the database or the session doesn't exist; it never creates
  a database.
- `session.tracer(meta=None)` starts a run. Run ids are integers assigned by the
  database, so runs started in parallel, by this process or others, never collide.
  For a label, put it in `meta`.
- `meta` can hold anything JSON-serializable, Pydantic models included.
- A session holds a database connection: `close()` it, or use `with`.

## What a trace holds

Each step records everything that went into its model call and came out of it: the
request (the window's messages, the config, the tool specs offered), the reply, and
the tool results. See `Request` in [model](model.md).

The step is stored as its parts. Every message, config and tool spec is an object
kept once per session under the hash of its content, and the step keeps the hashes.
A window that grows by two messages per step costs two new messages per step, and a
system prompt shared by every run is stored once. A message edited with
`model_copy(update=...)` has different content, so it's a different object.

```
sessions(id, data)          {"created", "meta"}
runs(id, session, data)     {"meta", "started"} + {"ended", "stop_reason"}
                                                or {"ended", "error": {"type", "message", "traceback"}}
steps(id, run, idx, data)   {"request": {"messages": [h, ...], "config": h, "tools": [h, ...]},
                             "assistant": h, "tool_results": [h, ...]}
objects(session, hash, kind, data)    kind: message | config | tool
info(key, value)            the database's id, random at creation
```

Only keys and ordering are columns; the rest is JSON, which SQLite can query
directly:

```sql
SELECT id, data->>'$.error.type' FROM runs WHERE data->>'$.error' IS NOT NULL;
SELECT tc.value->>'function_name' AS tool, count(*)
FROM objects, json_each(data, '$.tool_calls') AS tc
WHERE kind = 'message' GROUP BY tool;
```

Every write is committed before the call returns, so a crash loses nothing. A run
with neither a stop reason nor an error is still running, or was killed outright.

## Loading

```python
s = load_session("exp-1")              # db="protonous.db", opened read-only
s.meta                                 # dict
s.runs                                 # dict[int, Trace], in the order they started
trace = s.runs[1]
trace.steps                            # list[Step], exactly as recorded, requests included
trace.status                           # "done" | "failed" | "open" (still running, or killed)
trace.stop_reason                      # what tracer.end got, or None
trace.error                            # RunError(type, message, traceback) | None
trace.started, trace.ended             # ended is None while running (or if killed)
trace.usage                            # Usage summed over the run's steps
trace.deltas                           # list[RequestDelta], one per step (below)
s.usage                                # Usage summed over the whole session
```

A session is loaded from one consistent snapshot, and steps that share a message
share one `Message` object. For reading a session at a glance, see [cli](cli.md).

## Reading changes

To watch a database without loading it whole, read what changed since a cursor:

```python
changes = read_changes(db="protonous.db")              # everything, the first time
changes.runs       # RunInfo for new runs, and the current state of runs that were open
changes.steps      # StepSummary(id, run, model, usage, at) per step written since
later = read_changes(changes.cursor, db="protonous.db")   # only what's new since
```

It reads only rows past the cursor, plus the runs that were still open, from one
snapshot, read-only. Each database has a random id, kept in the cursor: a cursor
from another file at the same path (the database was replaced) is ignored, the read
starts over, and `changes.reset` says so. The monitor is built on it.

`RunInfo.status` is `done` (tracer.end was called), `failed` (it raised inside
`recording()`), or `open`. An open run may be running, or its process may have been
killed: the database can't tell which, so it doesn't guess.

## Searching

```python
search_runs("rate limit")          # ids of the runs whose messages say it
```

It looks at replies (their text, reasoning, and tool calls' names and arguments),
tool results, and user messages, not system messages: a shared system prompt would
otherwise match every run. A reply or tool result counts for the run whose step
produced it; a user message, for every run that sent it. The comparison ignores case
and accents (`store.fold`: `istanbul` finds `İSTANBUL`, `sehir` finds `şehir`), and
runs inside SQLite, so nothing is loaded to search.

## Request deltas

Every step's request holds its whole window, so reading them in full repeats the
same messages step after step. `request_delta(step, previous)` (and `trace.deltas`)
gives what changed instead, against what the model had already seen: the previous
request, then the previous step's reply and tool results.

```python
delta = trace.deltas[3]
delta.added       # messages in this request the model hadn't seen
delta.removed     # messages it had seen that this request dropped
delta.config      # the config, if it changed (None otherwise)
delta.tools       # the tool specs, if they changed (None otherwise)
delta.empty       # nothing changed
```

A loop that only appends each step to its history has empty deltas after the first
step, whose delta is its whole request. So what shows up is what the loop changed
itself: an evicted turn, a refreshed state message, another config or toolset.
Messages are compared as the model sees them (what is sent to the provider), so a
message rebuilt with the same text is no change.

## Where the database lives

Several processes on one machine can share a database: SQLite's WAL mode lets them
read while one writes, and writes are short. Two limits:

- **One kernel.** WAL coordinates through shared memory, so a network filesystem,
  or a bind mount across a VM boundary (a macOS host and a Docker container), is not
  safe. Containers on the same Docker VM sharing a volume are.
- **Keep it out of the agent's reach.** The database is the record of what agents
  did, and it holds every run's full context. A tool that can read or write files
  where the database is gives the agent both. Keep the database on the harness side,
  one per instance; don't share one writable database between agent sandboxes.
