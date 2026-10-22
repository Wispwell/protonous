"""The monitor's terminal UI (Textual): `protonous`, with no command.

The instances screen lists every instance under the search paths, refreshed every
`interval` seconds: runs by status, reported usage, and when each database was last
written, most recent first. Enter opens one (see monitor.instance). Polling runs in
a worker thread, one poll at a time, so reading databases never blocks the screen.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static

from .discovery import Instance
from .engine import Engine, InstanceSummary
from .instance import InstanceScreen
from .text import ago

POLL_EVERY = 1.0  # seconds

_COLUMNS = (
    ("instance", "Instance"),
    ("done", "Done"),
    ("failed", "Failed"),
    ("open", "Open"),
    ("tokens", "Tokens"),
    ("cost", "Cost"),
    ("written", "Last write"),
    ("note", ""),
)


class InstancesScreen(Screen[None]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "rescan", "Rescan"),
        Binding("q", "app.quit", "Quit"),
    ]

    def __init__(self, engine: Engine, interval: float) -> None:
        super().__init__()
        self.engine = engine
        self.interval = interval
        self._polling = False
        self._instances: dict[str, Instance] = {}  # by path, as last shown

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="summary")
        yield DataTable(id="instances", cursor_type="row", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        for key, label in _COLUMNS:
            table.add_column(label, key=key)
        self.poll()
        self.set_interval(self.interval, self.poll)

    def action_rescan(self) -> None:
        self.engine.refresh()
        self.poll()

    def poll(self) -> None:
        if self._polling:  # the last poll is still reading
            return
        self._polling = True
        self._poll()

    @work(thread=True)
    def _poll(self) -> None:
        try:
            summaries = self.engine.poll()
            missing = self.engine.discovery.missing()
        except BaseException:
            self.app.call_from_thread(self._done_polling)
            raise
        self.app.call_from_thread(self._show, summaries, missing)

    def _done_polling(self) -> None:
        self._polling = False

    def _show(self, summaries: list[InstanceSummary], missing: Sequence[Path]) -> None:
        self._polling = False
        paths = len(self.engine.discovery.search_paths)
        text = f"{len(summaries)} instance(s) under {paths} search path(s)"
        if missing:
            text += f" · {len(missing)} not found: {', '.join(map(str, missing))}"
        self.query_one("#summary", Static).update(text)

        table = self.query_one(DataTable)
        selected = None
        if table.row_count:
            selected = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        table.clear()
        self._instances = {str(s.instance.path): s.instance for s in summaries}
        now = datetime.now(UTC)
        for summary in sorted(summaries, key=_recent_first):
            table.add_row(*_cells(summary, now), key=str(summary.instance.path))
        if selected is not None and selected in {str(s.instance.path) for s in summaries}:
            table.move_cursor(row=table.get_row_index(selected))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        instance = self._instances.get(str(event.row_key.value))
        if instance is not None:
            self.app.push_screen(InstanceScreen(instance, self.interval))


def _recent_first(summary: InstanceSummary) -> tuple[bool, float, str]:
    written = summary.last_write.timestamp() if summary.last_write else 0.0
    return (summary.last_write is None, -written, summary.instance.name)


def _cells(summary: InstanceSummary, now: datetime) -> tuple[str | Text, ...]:
    usage = summary.usage
    failed = Text(str(summary.failed), style="bold red" if summary.failed else "")
    return (
        summary.instance.name,
        str(summary.done),
        failed,
        str(summary.open),
        f"{usage.total_tokens:,}" if usage.total_tokens is not None else "-",
        f"${usage.cost:.4f}" if usage.cost is not None else "-",
        ago((now - summary.last_write).total_seconds()) if summary.last_write else "-",
        Text(f"unreadable: {summary.error}", style="yellow") if summary.error else "",
    )


class MonitorApp(App[None]):
    TITLE = "protonous monitor"

    def __init__(self, engine: Engine, *, interval: float = POLL_EVERY) -> None:
        super().__init__()
        self.engine = engine
        self.interval = interval

    def get_default_screen(self) -> Screen[None]:
        return InstancesScreen(self.engine, self.interval)
