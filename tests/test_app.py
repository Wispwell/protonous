import os
import time

from textual.widgets import DataTable, Static

from protonous import ProviderError, Session
from protonous.monitor.app import MonitorApp
from protonous.monitor.engine import Engine


def _instance(path, *, done=0, failed=0, written=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Session.create("s", db=path) as session:
        for _ in range(done):
            session.tracer().end("done")
        for _ in range(failed):
            session.tracer().error(ProviderError("down"))
    if written is not None:  # pretend the database was last written `written` seconds ago
        for f in path.parent.iterdir():
            os.utime(f, (time.time() - written, time.time() - written))
    return path


async def _polled(app, pilot):
    await app.workers.wait_for_complete()
    await pilot.pause()


def _rows(app):
    table = app.screen.query_one(DataTable)
    return [[str(cell) for cell in table.get_row_at(i)] for i in range(table.row_count)]


async def test_the_instances_screen_lists_instances_most_recent_first(tmp_path):
    _instance(tmp_path / "old" / "protonous.db", done=2, written=600)
    _instance(tmp_path / "new" / "protonous.db", done=1, failed=1)
    app = MonitorApp(Engine([tmp_path, tmp_path / "gone"]), interval=60)
    async with app.run_test() as pilot:
        await _polled(app, pilot)
        rows = _rows(app)
        assert [row[:4] for row in rows] == [["new", "1", "1", "0"], ["old", "2", "0", "0"]]
        assert rows[0][6].endswith("s ago") and rows[1][6] == "10m ago"
        summary = str(app.screen.query_one("#summary", Static).render())
        assert summary.startswith("2 instance(s) under 2 search path(s) · 1 not found")


async def test_rescan_finds_new_instances_and_keeps_the_selected_row(tmp_path):
    _instance(tmp_path / "a" / "protonous.db", written=60)
    _instance(tmp_path / "b" / "protonous.db", written=120)
    app = MonitorApp(Engine([tmp_path]), interval=60)
    async with app.run_test() as pilot:
        await _polled(app, pilot)
        await pilot.press("down")  # select "b", the older one
        _instance(tmp_path / "c" / "protonous.db")  # newest: will sort first
        await pilot.press("r")
        await _polled(app, pilot)
        assert [row[0] for row in _rows(app)] == ["c", "a", "b"]
        table = app.screen.query_one(DataTable)
        assert table.get_row_at(table.cursor_row)[0] == "b"  # still on the same instance


async def test_an_unreadable_instance_shows_its_error(tmp_path, monkeypatch):
    from protonous.monitor import engine as module

    _instance(tmp_path / "a" / "protonous.db", done=1)

    def fail(*args, **kwargs):
        raise OSError("disk went away")

    monkeypatch.setattr(module, "read_changes", fail)
    app = MonitorApp(Engine([tmp_path]), interval=60)
    async with app.run_test() as pilot:
        await _polled(app, pilot)
        [row] = _rows(app)
        assert row[7] == "unreadable: OSError: disk went away"


async def test_q_quits(tmp_path):
    _instance(tmp_path / "a" / "protonous.db")
    app = MonitorApp(Engine([tmp_path]), interval=60)
    async with app.run_test() as pilot:
        await _polled(app, pilot)
        await pilot.press("q")
    assert app.return_code == 0
