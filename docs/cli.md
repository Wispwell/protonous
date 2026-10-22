# CLI

```bash
protonous replay <session_id>              # from ./protonous.db
protonous replay <session_id> --db PATH
protonous replay <session_id> --full       # don't cut long text; list changed messages; print tracebacks
```

`replay` prints a session without querying the database by hand: one line per run,
one line per event. The database is opened read-only.

```
session demo-20261022-161512 · created 2026-10-22 16:15:12 UTC · 1 run(s) · 3,793 tokens (3,471 in, 322 out) · $0.0017
meta: {"demo": "notepad"}

run 1 · done · 4 step(s) · 3,793 tokens (3,471 in, 322 out) · $0.0017
  meta: {"task": "Compute (17 + 25) * 3. Write the result to the notepad, then state it."}
  [0] request: +3 -0 message(s) · model ~anthropic/claude-haiku-latest · tools: add, multiply, write_note
  [0] add({"a": 17, "b": 25}) → 42.0
  [1] multiply({"a": 42, "b": 3}) → 126.0
  [2] write_note({"text": "(17 + 25) * 3 = 126"}) → noted (1 note(s) total)
  [3] request: +1 -1 message(s)
  [3] says: The result is **126**.
```

- Run status is `done`, `max_steps` (whatever your loop passed to `tracer.end`),
  `ERROR <type>: <message>`, or `unfinished` (still running, or killed).
- Tokens and cost are what the provider reported, summed per run and per session;
  they're left out when nothing was reported.
- A `request:` line appears only where the request differs from what the model had
  already seen (see [request deltas](sessions.md#request-deltas)): the first step,
  then an eviction, a refreshed message, a new config or toolset. With `--full` the
  added (`+`) and removed (`-`) messages follow it.
- `→` is a tool result, `✗` an error result.
- Text is flattened to one line and cut at 160 characters unless `--full`.

A missing database or session exits with status 1.
