"""Text formats shared by the monitor's views (`replay` and the terminal UI)."""
from __future__ import annotations

from protonous import Message, RequestDelta, Step


def ago(seconds: float) -> str:
    """`12s ago`, `5m ago`, `3h ago`, `2d ago`."""
    seconds = max(seconds, 0.0)
    if seconds < 60:
        return f"{seconds:.0f}s ago"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m ago"
    if seconds < 86400:
        return f"{seconds / 3600:.0f}h ago"
    return f"{seconds / 86400:.0f}d ago"


def request_text(delta: RequestDelta) -> str | None:
    """`+1 -1 message(s) · model x · tools: a, b`: what changed in a request, or
    None if nothing did."""
    if delta.empty:
        return None
    parts = []
    if delta.added or delta.removed:
        parts.append(f"+{len(delta.added)} -{len(delta.removed)} message(s)")
    if delta.config is not None:
        parts.append(f"model {delta.config.model}")
    if delta.tools is not None:
        parts.append(f"tools: {', '.join(t.name for t in delta.tools) or '(none)'}")
    return " · ".join(parts)


def message_text(message: Message) -> str:
    """`role: content`, or `role: call(args), ...` for a reply that calls tools."""
    if message.tool_calls:
        calls = ", ".join(f"{c.function_name}({c.function_arguments})" for c in message.tool_calls)
        return f"{message.role.value}: {calls}"
    return f"{message.role.value}: {message.content or ''}"


def step_events(step: Step) -> list[str]:
    """What happened in a step, in order: what the agent thinks, each tool call with
    its result (`→`, or `✗` for an error result), and what it says. Not cut."""
    reply = step.assistant
    events = []
    if reply.reasoning and reply.reasoning.strip():
        events.append(f"thinks: {reply.reasoning.strip()}")
    for call, result in zip(reply.tool_calls, step.tool_results, strict=False):
        mark = "✗" if result.extras.get("error") else "→"
        events.append(f"{call.function_name}({call.function_arguments}) {mark} {result.content}")
    if reply.content and reply.content.strip():
        events.append(f"says: {reply.content.strip()}")
    return events


def one_line(text: str, width: int | None = None) -> str:
    """Whitespace runs (newlines included) collapsed to one space; cut to `width`
    with an ellipsis if given."""
    flat = " ".join(text.split())
    if width is None or len(flat) <= width:
        return flat
    return flat[: width - 1] + "…"
