"""The `protonous` command.

    protonous replay <session_id> [--db PATH] [--full]
    protonous instances [--path PATH ...]
    protonous paths add|remove <path>
    protonous paths list

`instances` lists the trace databases under the saved search paths (or only under
the given --path ones, for this command), one line each. `paths` manages the saved
list (see monitor.config). These two need the `cli` extra; `replay` doesn't.

`replay` prints a session as one line per run and one line per event (what the
agent thinks, each tool call with its result, its final answer). A step's request is
shown only where it differs from what the model had already seen (see RequestDelta):
the first step, an eviction, a refreshed message, a new config or toolset. Text is
cut to one line unless --full, which also lists the messages added and removed and
prints the traceback of a failed run. The database is opened read-only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from protonous import (
    Message,
    ProtonousError,
    RequestDelta,
    SessionTrace,
    Step,
    Trace,
    Usage,
    load_session,
)
from protonous.store import DEFAULT_PATH

if TYPE_CHECKING:
    from .discovery import Instance

WIDTH = 160


def render_session(session: SessionTrace, *, full: bool = False) -> list[str]:
    created = session.created.strftime("%Y-%m-%d %H:%M:%S %Z")
    runs = f"{len(session.runs)} run(s)"
    lines = [f"session {session.id} · created {created} · {runs}{_usage_text(session.usage)}"]
    if session.meta:
        lines.append(_cut(f"meta: {json.dumps(session.meta, ensure_ascii=False)}", full))
    for trace in session.runs.values():
        lines.append("")
        lines.extend(render_run(trace, full=full))
    return lines


def render_run(trace: Trace, *, full: bool = False) -> list[str]:
    def cut(text: str) -> str:
        return _cut(text, full)

    if trace.error is not None:
        status = f"ERROR {trace.error.type}: {trace.error.message}"
    else:
        status = trace.stop_reason or "unfinished"
    lines = [cut(f"run {trace.id} · {status} · {len(trace.steps)} step(s){_usage_text(trace.usage)}")]
    if trace.meta:
        lines.append(cut(f"  meta: {json.dumps(trace.meta, ensure_ascii=False)}"))
    for i, (step, delta) in enumerate(zip(trace.steps, trace.deltas, strict=True)):
        lines.extend(cut(f"  {line}") for line in render_request(i, delta, full=full))
        lines.extend(cut(f"  {line}") for line in render_step(i, step))
    if full and trace.error is not None:
        lines.extend(f"  {line}" for line in trace.error.traceback.rstrip().splitlines())
    return lines


def render_request(index: int, delta: RequestDelta, *, full: bool = False) -> list[str]:
    """What changed in the request, or nothing if nothing did. With `full`, the added
    (`+`) and removed (`-`) messages follow, one line each. Not cut."""
    if delta.empty:
        return []
    parts = []
    if delta.added or delta.removed:
        parts.append(f"+{len(delta.added)} -{len(delta.removed)} message(s)")
    if delta.config is not None:
        parts.append(f"model {delta.config.model}")
    if delta.tools is not None:
        parts.append(f"tools: {', '.join(t.name for t in delta.tools) or '(none)'}")
    lines = [f"[{index}] request: {' · '.join(parts)}"]
    if full:
        lines.extend(f"[{index}]   + {_message_text(m)}" for m in delta.added)
        lines.extend(f"[{index}]   - {_message_text(m)}" for m in delta.removed)
    return lines


def _message_text(message: Message) -> str:
    if message.tool_calls:
        calls = ", ".join(f"{c.function_name}({c.function_arguments})" for c in message.tool_calls)
        return f"{message.role.value}: {calls}"
    return f"{message.role.value}: {message.content or ''}"


def render_step(index: int, step: Step) -> list[str]:
    """One step's events: what the agent thinks, each tool call with its result
    (`→`, or `✗` for an error result), and what it says. Not cut."""
    reply = step.assistant
    lines = []
    if reply.reasoning and reply.reasoning.strip():
        lines.append(f"[{index}] thinks: {reply.reasoning.strip()}")
    for call, result in zip(reply.tool_calls, step.tool_results, strict=False):
        mark = "✗" if result.extras.get("error") else "→"
        lines.append(f"[{index}] {call.function_name}({call.function_arguments}) {mark} {result.content}")
    if reply.content and reply.content.strip():
        lines.append(f"[{index}] says: {reply.content.strip()}")
    return lines


def _usage_text(usage: Usage) -> str:
    """` · 3,812 tokens (3,500 in, 312 out) · $0.0021`, or "" if nothing was reported."""
    parts = []
    if usage.total_tokens is not None:
        detail = ""
        if usage.prompt_tokens is not None and usage.completion_tokens is not None:
            detail = f" ({usage.prompt_tokens:,} in, {usage.completion_tokens:,} out)"
        parts.append(f"{usage.total_tokens:,} tokens{detail}")
    if usage.cost is not None:
        parts.append(f"${usage.cost:.4f}")
    return "".join(f" · {part}" for part in parts)


def _cut(text: str, full: bool) -> str:
    """One line, at most WIDTH characters; the leading indent is kept."""
    if full:
        return text
    body = text.lstrip(" ")
    flat = " " * (len(text) - len(body)) + " ".join(body.split())
    return flat if len(flat) <= WIDTH else flat[: WIDTH - 1] + "…"


def render_instances(instances: list[Instance], now: float | None = None) -> list[str]:
    """One line per instance: name, sizes, last write, path."""
    from protonous.store import Store

    now = time.time() if now is None else now
    rows = []
    for instance in instances:
        try:
            with Store.open(instance.path, readonly=True) as store:
                counts = store.counts()
        except ProtonousError as e:
            rows.append((instance.name, f"unreadable: {e}", "", str(instance.path)))
            continue
        size = sum(_size(instance.path, suffix) for suffix in ("", "-wal"))
        written = max(_mtime(instance.path, suffix) for suffix in ("", "-wal"))
        details = (
            f"{counts['sessions']} session(s) · {counts['runs']} run(s) · "
            f"{counts['steps']} step(s) · {_bytes_text(size)}"
        )
        rows.append((instance.name, details, f"written {_ago(now - written)}", str(instance.path)))
    width = max((len(row[0]) for row in rows), default=0)
    return [f"{name:<{width}}  {' · '.join(p for p in (details, written) if p)}  {path}"
            for name, details, written, path in rows]


def _size(path: Path, suffix: str) -> int:
    try:
        return path.with_name(path.name + suffix).stat().st_size
    except OSError:
        return 0


def _mtime(path: Path, suffix: str) -> float:
    try:
        return path.with_name(path.name + suffix).stat().st_mtime
    except OSError:
        return 0.0


def _bytes_text(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KB", "MB", "GB"):
        value /= 1024
        if value < 1024 or unit == "GB":
            break
    return f"{value:.1f} {unit}"


def _ago(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    if seconds < 60:
        return f"{seconds:.0f}s ago"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m ago"
    if seconds < 86400:
        return f"{seconds / 3600:.0f}h ago"
    return f"{seconds / 86400:.0f}d ago"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="protonous")
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="print a session, one line per event")
    replay.add_argument("session_id", help="the session's id")
    replay.add_argument(
        "--db", default=DEFAULT_PATH, help=f"trace database (default: {DEFAULT_PATH})"
    )
    replay.add_argument(
        "--full", action="store_true", help="don't cut long text; print tracebacks"
    )

    instances = commands.add_parser("instances", help="list the trace databases found")
    instances.add_argument(
        "--path", action="append", type=Path, metavar="PATH",
        help="search only here, without saving it (repeatable)",
    )

    paths = commands.add_parser("paths", help="manage the saved search paths")
    actions = paths.add_subparsers(dest="action", required=True)
    for action, text in (("add", "save a search path"), ("remove", "forget a search path")):
        actions.add_parser(action, help=text).add_argument("path", type=Path)
    actions.add_parser("list", help="show the saved search paths and the config file")

    args = parser.parse_args(argv)
    try:
        match args.command:
            case "replay":
                session = load_session(args.session_id, db=args.db)
                print("\n".join(render_session(session, full=args.full)))
            case "instances":
                return _instances(args.path)
            case "paths":
                return _paths(args.action, getattr(args, "path", None))
    except ProtonousError as e:
        print(f"protonous: {e}", file=sys.stderr)
        return 1
    return 0


def _instances(paths: list[Path] | None) -> int:
    from . import config
    from .discovery import Discovery

    search_paths = [config.absolute(p) for p in paths] if paths else config.load().paths
    if not search_paths:
        print("protonous: no search paths; add one with: protonous paths add <dir>", file=sys.stderr)
        return 1
    discovery = Discovery(search_paths)
    for missing in discovery.missing():
        print(f"protonous: not found: {missing}", file=sys.stderr)
    found = discovery.scan()
    print(f"{len(found)} instance(s) under {len(search_paths)} search path(s)")
    for line in render_instances(found):
        print(line)
    return 0


def _paths(action: str, path: Path | None) -> int:
    from . import config

    match action:
        case "add":
            assert path is not None
            added = config.add_path(path)
            note = "" if config.absolute(path).exists() else " (doesn't exist yet)"
            print(f"{'added' if added else 'already saved'}: {config.absolute(path)}{note}")
        case "remove":
            assert path is not None
            removed = config.remove_path(path)
            print(f"{'removed' if removed else 'not saved'}: {config.absolute(path)}")
            return 0 if removed else 1
        case "list":
            print(f"config: {config.config_path()}")
            saved = config.load().paths
            if not saved:
                print("no saved paths; add one with: protonous paths add <dir>")
            for p in saved:
                print(f"{p}{'' if p.exists() else '  (not found)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
