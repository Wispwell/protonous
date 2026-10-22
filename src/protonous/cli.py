"""The `protonous` command.

    protonous replay <session_id> [--db PATH] [--full]

`replay` prints a session as one line per run and one line per event (what the
agent thinks, each tool call with its result, its final answer). Text is cut to one
line unless --full, which also prints the traceback of a failed run. The database
is opened read-only.
"""
from __future__ import annotations

import argparse
import json
import sys

from .context import Usage
from .errors import ProtonousError
from .model import Step
from .store import DEFAULT_PATH
from .trace import SessionTrace, Trace, load_session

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
    for i, step in enumerate(trace.steps):
        lines.extend(cut(f"  {line}") for line in render_step(i, step))
    if full and trace.error is not None:
        lines.extend(f"  {line}" for line in trace.error.traceback.rstrip().splitlines())
    return lines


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
    args = parser.parse_args(argv)

    try:
        session = load_session(args.session_id, db=args.db)
    except ProtonousError as e:
        print(f"protonous: {e}", file=sys.stderr)
        return 1
    print("\n".join(render_session(session, full=args.full)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
