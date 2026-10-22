"""The instance screen: one trace database, its sessions, runs and steps.

    header       the database (path, size, schema, row counts) and its runs' summary
    tree         sessions → runs, newest first; expanding a run lists its steps,
                 grouped, not collapsible: the request (as a delta, when it changed),
                 what the agent thought, its tool calls and results, what it said
    detail pane  the full text of the highlighted line (`w` on a step: its whole
                 request window instead)

The screen polls like the instances screen: `read_changes` with its own cursor
keeps runs current, and an expanded run that changed is loaded again. An open run
with no step for QUIET_AFTER is marked, which says only that: nothing was written.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Footer, Header, Static, Tree
from textual.widgets.tree import TreeNode

from protonous import (
    ChangeCursor,
    ProtonousError,
    RunInfo,
    SessionInfo,
    Step,
    Trace,
    Usage,
    load_run,
    load_sessions,
    read_changes,
)
from protonous.store import SCHEMA_VERSION, Store

from .discovery import Instance
from .engine import last_write
from .text import ago, message_text, one_line, request_text, step_events

QUIET_AFTER = timedelta(minutes=5)
LINE_WIDTH = 160


@dataclass
class RunState:
    info: RunInfo
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    model: str | None = None  # of its latest step
    last_step: datetime | None = None

    def quiet(self, now: datetime) -> bool:
        """Open, and nothing written for QUIET_AFTER (since it started, if no step yet)."""
        since = self.last_step or self.info.started
        return self.info.status == "open" and now - since >= QUIET_AFTER


class InstanceView:
    """What the instance screen shows, kept current; no UI in here."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.cursor = ChangeCursor()
        self.sessions: dict[str, SessionInfo] = {}
        self.runs: dict[int, RunState] = {}
        self.counts: dict[str, int] = {}

    def refresh(self) -> tuple[list[str], set[int]]:
        """Read what changed. Returns the sessions that are new and the runs that are
        new or changed."""
        changes = read_changes(self.cursor, db=self.path)
        sessions = load_sessions(db=self.path)
        with Store.open(self.path, readonly=True) as store:
            self.counts = store.counts()
        if changes.reset:
            self.sessions.clear()
            self.runs.clear()
        self.cursor = changes.cursor
        new_sessions = [s.id for s in sessions if s.id not in self.sessions]
        self.sessions = {s.id: s for s in sessions}
        changed = set()
        for info in changes.runs:
            state = self.runs.get(info.id)
            if state is None:
                self.runs[info.id] = RunState(info)
            elif state.info != info:
                state.info = info
            else:
                continue
            changed.add(info.id)
        for step in changes.steps:
            state = self.runs[step.run]
            state.steps += 1
            state.usage = state.usage + step.usage
            state.model = step.model
            state.last_step = step.at
            changed.add(step.run)
        return new_sessions, changed

    def totals(self) -> tuple[dict[str, int], Usage]:
        counts = {"done": 0, "failed": 0, "open": 0}
        usage = Usage()
        for state in self.runs.values():
            counts[state.info.status] += 1
            usage = usage + state.usage
        return counts, usage


# -- what the tree's nodes hold --------------------------------------------------------


@dataclass(frozen=True)
class SessionNode:
    id: str


@dataclass(frozen=True)
class RunNode:
    id: int


@dataclass(frozen=True)
class LineNode:
    text: str  # in full; the label is cut
    step: Step | None = None


NodeData = SessionNode | RunNode | LineNode


class InstanceScreen(Screen[None]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("w", "window", "Full window"),
        Binding("q", "app.quit", "Quit"),
    ]
    DEFAULT_CSS = """
    InstanceScreen #header { padding: 0 1; height: auto; }
    InstanceScreen Tree { height: 1fr; }
    InstanceScreen #detail { height: 10; border-top: solid $primary; padding: 0 1; }
    """

    def __init__(self, instance: Instance, interval: float) -> None:
        super().__init__()
        self.instance = instance
        self.interval = interval
        self.view = InstanceView(instance.path)
        self._polling = False
        self._session_nodes: dict[str, TreeNode[NodeData]] = {}
        self._run_nodes: dict[int, TreeNode[NodeData]] = {}
        self._loaded: dict[int, Trace] = {}  # expanded runs, as last loaded

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="header")
        tree: Tree[NodeData] = Tree(self.instance.name, id="tree")
        tree.show_root = False
        yield tree
        with VerticalScroll(id="detail"):
            yield Static(id="detail-text")
        yield Footer()

    def on_mount(self) -> None:
        self.poll()
        self.set_interval(self.interval, self.poll)

    # -- polling ---------------------------------------------------------------------

    def poll(self) -> None:
        if self._polling:
            return
        self._polling = True
        self._poll(set(self._loaded))

    @work(thread=True)
    def _poll(self, expanded: set[int]) -> None:
        try:
            new_sessions, changed = self.view.refresh()
            reloaded = {run: load_run(run, db=self.instance.path) for run in changed & expanded}
        except (ProtonousError, OSError) as e:
            self.app.call_from_thread(self._failed, e)
            return
        except BaseException:
            self.app.call_from_thread(self._done)
            raise
        self.app.call_from_thread(self._apply, new_sessions, changed, reloaded)

    def _done(self) -> None:
        self._polling = False

    def _failed(self, error: Exception) -> None:
        self._polling = False
        self.query_one("#header", Static).update(
            Text(f"{self.instance.path}\nunreadable: {type(error).__name__}: {error}", style="yellow")
        )

    def _apply(self, new_sessions: list[str], changed: set[int], reloaded: dict[int, Trace]) -> None:
        self._polling = False
        tree = self.query_one(Tree)
        now = datetime.now(UTC)
        first_load = not self._session_nodes
        for session_id in sorted(new_sessions, key=lambda s: self.view.sessions[s].created):
            # newest first: each newer session goes on top
            session_node = tree.root.add("", SessionNode(session_id), before=0, expand=False)
            self._session_nodes[session_id] = session_node
        if first_load and tree.root.children:
            tree.root.children[0].expand()  # where things are happening now
        for run_id in sorted(changed):
            state = self.view.runs[run_id]
            run_node = self._run_nodes.get(run_id)
            if run_node is None:
                parent = self._session_nodes[state.info.session]
                run_node = parent.add("", RunNode(run_id), before=0, allow_expand=True)
                self._run_nodes[run_id] = run_node
            if run_id in reloaded:
                self._fill(run_node, reloaded[run_id])
        for run_id, node in self._run_nodes.items():  # ages and quiet marks move on
            node.set_label(self._run_label(self.view.runs[run_id], now))
        for session_id, node in self._session_nodes.items():
            node.set_label(self._session_label(session_id))
        self._show_header(now)
        if tree.cursor_node is not None:
            self._show_detail(tree.cursor_node)

    # -- the tree --------------------------------------------------------------------

    def on_tree_node_expanded(self, event: Tree.NodeExpanded[NodeData]) -> None:
        data = event.node.data
        if isinstance(data, RunNode) and data.id not in self._loaded:
            self._load(data.id)

    def on_tree_node_collapsed(self, event: Tree.NodeCollapsed[NodeData]) -> None:
        data = event.node.data
        if isinstance(data, RunNode):  # stop keeping it current
            self._loaded.pop(data.id, None)

    @work(thread=True)
    def _load(self, run_id: int) -> None:
        try:
            trace = load_run(run_id, db=self.instance.path)
        except (ProtonousError, OSError) as e:
            self.app.call_from_thread(self.notify, f"run {run_id}: {e}", severity="error")
            return
        self.app.call_from_thread(self._fill, self._run_nodes[run_id], trace)

    def _fill(self, node: TreeNode[NodeData], trace: Trace) -> None:
        self._loaded[trace.id] = trace
        node.remove_children()
        tokens = [step.usage.total_tokens for step in trace.steps]
        for i, (step, delta) in enumerate(zip(trace.steps, trace.deltas, strict=True)):
            request = request_text(delta)
            events = ([f"request: {request}"] if request else []) + step_events(step)
            for j, event in enumerate(events or ["(empty reply)"]):
                prefix = f"step {i:<3}" if j == 0 else " " * 8
                suffix = f" · {tokens[i]:,} tok" if j == 0 and tokens[i] is not None else ""
                shown = one_line(event, LINE_WIDTH)
                label = Text(f"{prefix} {shown}{suffix}")
                start, end = len(prefix) + 1, len(prefix) + 1 + len(shown)
                if event.startswith("thinks: "):
                    label.stylize("italic dim", start, end)
                if " ✗ " in event:
                    label.stylize("red", start, end)
                node.add_leaf(label, LineNode(event, step))
        if trace.error is not None:
            node.add_leaf(
                Text(f"✗ {trace.error.type}: {one_line(trace.error.message, LINE_WIDTH)}", style="bold red"),
                LineNode(trace.error.traceback),
            )

    def _session_label(self, session_id: str) -> Text:
        session = self.view.sessions[session_id]
        runs = sum(1 for state in self.view.runs.values() if state.info.session == session_id)
        label = f"session {session_id} · {session.created:%Y-%m-%d %H:%M} · {runs} run(s)"
        if session.meta:
            label += f" · meta {one_line(json.dumps(session.meta, ensure_ascii=False), 80)}"
        return Text(label, style="bold")

    def _run_label(self, state: RunState, now: datetime) -> Text:
        info = state.info
        parts = [f"run {info.id}", info.status, f"{state.steps} step(s)"]
        if state.model:
            parts.append(state.model)
        if state.usage.total_tokens is not None:
            parts.append(f"{state.usage.total_tokens:,} tok")
        if state.usage.cost is not None:
            parts.append(f"${state.usage.cost:.4f}")
        if info.error is not None:
            parts.append(one_line(f"{info.error.type}: {info.error.message}", 80))
        if info.status == "open":
            since = state.last_step or info.started
            parts.append(f"last step {ago((now - since).total_seconds())}")
        label = Text(" · ".join(parts))
        if info.status == "failed":
            label.stylize("red")
        if state.quiet(now):
            label.append(" ⚠", style="bold yellow")
        return label

    # -- header and detail pane ------------------------------------------------------

    def _show_header(self, now: datetime) -> None:
        counts, usage = self.view.totals()
        size = sum(_size(self.instance.path, suffix) for suffix in ("", "-wal"))
        c = self.view.counts
        written = last_write(self.instance.path)
        lines = [
            f"{self.instance.name} · {self.instance.path}",
            (
                f"{_bytes_text(size)} · schema v{SCHEMA_VERSION} · {c.get('sessions', 0)} sessions"
                f" · {c.get('runs', 0)} runs · {c.get('steps', 0)} steps"
                f" · {c.get('objects', 0)} objects"
            ),
            " · ".join(
                [f"{counts['done']} done", f"{counts['failed']} failed", f"{counts['open']} open"]
                + ([f"{usage.total_tokens:,} tokens"] if usage.total_tokens is not None else [])
                + ([f"${usage.cost:.4f}"] if usage.cost is not None else [])
                + ([f"written {ago((now - written).total_seconds())}"] if written else [])
            ),
        ]
        self.query_one("#header", Static).update("\n".join(lines))

    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted[NodeData]) -> None:
        self._show_detail(event.node)

    def _show_detail(self, node: TreeNode[NodeData]) -> None:
        self.query_one("#detail-text", Static).update(Text(self._detail(node.data)))

    def _detail(self, data: NodeData | None) -> str:
        match data:
            case SessionNode(id=session_id):
                session = self.view.sessions[session_id]
                meta = json.dumps(session.meta, ensure_ascii=False, indent=2)
                return f"session {session_id}\ncreated {session.created}\nmeta {meta}"
            case RunNode(id=run_id):
                info = self.view.runs[run_id].info
                lines = [
                    f"run {run_id} · {info.status} · session {info.session}",
                    f"started {info.started}" + (f" · ended {info.ended}" if info.ended else ""),
                ]
                if info.stop_reason:
                    lines.append(f"stop reason: {info.stop_reason}")
                lines.append(f"meta {json.dumps(info.meta, ensure_ascii=False, indent=2)}")
                if info.error is not None:
                    lines.append(info.error.traceback.rstrip())
                return "\n".join(lines)
            case LineNode(text=text):
                return text
        return ""

    def action_window(self) -> None:
        """Show the highlighted step's whole request in the detail pane."""
        node = self.query_one(Tree).cursor_node
        data = node.data if node is not None else None
        if not isinstance(data, LineNode) or data.step is None:
            self.notify("highlight a step line to see its request")
            return
        request = data.step.request
        tools = ", ".join(t.name for t in request.tools) or "(none)"
        lines = [f"model {request.config.model} · tools: {tools}", ""]
        lines.extend(message_text(m) for m in request.messages)
        self.query_one("#detail-text", Static).update(Text("\n".join(lines)))


def _size(path: Path, suffix: str) -> int:
    try:
        return path.with_name(path.name + suffix).stat().st_size
    except OSError:
        return 0


def _bytes_text(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KB", "MB", "GB"):
        value /= 1024
        if value < 1024 or unit == "GB":
            break
    return f"{value:.1f} {unit}"
