# CLI and monitor

The `protonous` command is the monitor's, which lives outside the framework
(`protonous.monitor`, never imported by the core). `replay` works with a plain
install; finding instances needs the monitor's extra:

```bash
pip install 'protonous[cli]'     # in the monitoring environment, not in the instances
```

## The monitor

```bash
protonous                      # on the saved search paths (see below)
protonous --path /mnt/traces   # only on this path, without saving it
```

A terminal UI listing every instance found, refreshed every second: runs done,
failed and open, the tokens and cost providers reported, and when each database was
last written, most recent first. `r` searches the paths again right away (they are
also searched every 10 seconds), `q` quits. Instances it can't read show why.

Enter opens an instance:

- **Header**: the database (path, size, schema, row counts) and its runs' summary.
- **Tree**: sessions, then their runs, newest first; the newest session starts
  expanded. A run shows its status, steps, model, tokens and cost; an open run, how
  long since its last step, marked `⚠` after 5 minutes without one (a fact, not a
  verdict: it may be thinking). Expanding a run lists its steps, grouped: the request
  when it changed (see [request deltas](sessions.md#request-deltas)), what the agent
  thought, its tool calls and results, what it said, and the step's tokens.
- **Filters**, above the tree: status (all, done, failed, open, or quiet: open with
  no step for 5 minutes), model and tool (from what the runs used), and a text search
  (`/` jumps to it). Runs that don't pass every filter are dimmed, not hidden, and
  sessions show how many of their runs match. Inside an expanded run, lines matching
  the search are highlighted. `esc` in a filter clears it.
- **Detail pane**: the full text of the highlighted line; for a run, its meta and
  traceback. `w` on a step shows its whole request instead: model, tools, and every
  message in the window.

Everything stays live: new sessions and runs appear, statuses change in place, and
an expanded open run grows as its steps are written. `esc` goes back.

## Reading one session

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

## Finding instances

An instance is one trace database: one per agent instance, wherever it writes.
The monitor finds them under a list of search paths you save:

```bash
protonous paths add ~/experiments/goal-src     # a directory, searched recursively
protonous paths add /traces/one/exp1.db        # or one database file
protonous paths list                           # the saved paths, and where they're saved
protonous paths remove /traces/one/exp1.db

protonous instances                            # every instance under the saved paths
protonous instances --path /mnt/traces         # only under this path, without saving it
```

```
2 instance(s) under 1 search path(s)
deep/run-b/exp1  3 done · 0 failed · 0 open · 11,442 tokens (10,628 in, 814 out) · $0.0062 · written 14m ago  /…/exp1.db
run-a            2 done · 1 failed · 1 open · 8,120 tokens (7,511 in, 609 out) · $0.0044 · written 5s ago  /…/protonous.db
```

Each line holds facts only: runs by status (`open` means not ended yet: running, or
killed; the database can't tell which), the usage providers reported for their
steps, and when the database was last written.

- Every `*.db` file under a search path is a candidate. A file counts if it is a
  protonous trace database (checked by its header, then its schema, read-only);
  others, like an app's own SQLite file, are skipped. Each file is checked once
  until it changes.
- An instance is named after its place under the search path that found it:
  `run-a/protonous.db` is `run-a`, `exp1.db` is `exp1`. A database reached through
  two overlapping paths is listed once; names that would clash show the full path.
- Search paths that don't exist are reported and skipped, so a mount that comes and
  goes doesn't break anything.
- The paths are saved in `monitor.json` in your config directory (`~/.config/protonous`
  on Linux, `~/Library/Application Support/protonous` on macOS, `%APPDATA%\protonous`
  on Windows), or in `$PROTONOUS_CONFIG_DIR` if set.
- The monitor only reads, and works on a read-only mount of the instances'
  directories, whether their writers are running or not.
