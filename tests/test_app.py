import os
import time
from datetime import UTC, datetime, timedelta

from fakes import REQUEST
from textual.widgets import DataTable, Static, Tree

from protonous import Message, ProviderError, Role, Session, Step, ToolCall, Usage
from protonous.monitor.app import MonitorApp
from protonous.monitor.engine import Engine
from protonous.monitor.instance import InstanceScreen, InstanceView, LineNode, RunNode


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


# -- the instance screen ---------------------------------------------------------------


def _step(text="ok", *, tokens=100, at=None, call=None):
    reply = Message(
        role=Role.ASSISTANT, content=None if call else text,
        usage=Usage(total_tokens=tokens, cost=tokens / 1e6),
        tool_calls=(ToolCall(id="c1", function_name=call, function_arguments="{}"),) if call else (),
        **({"timestamp": at} if at else {}),
    )
    results = (Message(role=Role.TOOL, content="42", tool_call_id="c1"),) if call else ()
    return Step(request=REQUEST, assistant=reply, tool_results=results)


def test_the_instance_view_follows_sessions_runs_and_steps(tmp_path):
    db = tmp_path / "a" / "protonous.db"
    db.parent.mkdir()
    session = Session.create("s1", db=db)
    tracer = session.tracer()
    tracer.step(_step(tokens=10))
    view = InstanceView(db)
    new_sessions, changed = view.refresh()
    assert new_sessions == ["s1"] and changed == {tracer.id}
    assert view.runs[tracer.id].steps == 1 and view.counts["steps"] == 1

    tracer.step(_step(tokens=5))
    tracer.end("done")
    other = Session.create("s2", db=db)
    second = other.tracer()
    new_sessions, changed = view.refresh()
    assert new_sessions == ["s2"] and changed == {tracer.id, second.id}
    state = view.runs[tracer.id]
    assert state.info.status == "done" and state.steps == 2 and state.usage.total_tokens == 15
    assert view.refresh() == ([], set())  # nothing new
    counts, usage = view.totals()
    assert counts == {"done": 1, "failed": 0, "open": 1} and usage.total_tokens == 15
    session.close()
    other.close()


def test_an_open_run_is_quiet_after_five_minutes_without_a_step(tmp_path):
    db = tmp_path / "a" / "protonous.db"
    db.parent.mkdir()
    old = datetime.now(UTC) - timedelta(minutes=6)
    with Session.create("s", db=db) as session:
        session.tracer().step(_step(at=old))
        session.tracer().step(_step())
        done = session.tracer()
        done.step(_step(at=old))
        done.end("done")
    view = InstanceView(db)
    view.refresh()
    now = datetime.now(UTC)
    assert [view.runs[i].quiet(now) for i in sorted(view.runs)] == [True, False, False]


async def _open_instance(app, pilot):
    await _polled(app, pilot)
    await pilot.press("enter")
    await _polled(app, pilot)
    assert isinstance(app.screen, InstanceScreen)
    return app.screen


def _labels(node):
    return [str(child.label) for child in node.children]


async def test_the_instance_screen_shows_sessions_and_runs_newest_first(tmp_path):
    db = tmp_path / "a" / "protonous.db"
    db.parent.mkdir()
    with Session.create("first", db=db) as session:
        session.tracer().end("done")
    with Session.create("second", {"condition": "b"}, db=db) as session:
        session.tracer().end("done")
        session.tracer().error(ProviderError("HTTP 429: slow down"))
    app = MonitorApp(Engine([tmp_path]), interval=60)
    async with app.run_test() as pilot:
        screen = await _open_instance(app, pilot)
        root = screen.query_one(Tree).root
        assert [label.split(" · ")[0] for label in _labels(root)] == ["session second", "session first"]
        assert root.children[0].is_expanded and not root.children[1].is_expanded
        runs = _labels(root.children[0])
        assert runs[0].startswith("run 3 · failed · 0 step(s)") and "HTTP 429" in runs[0]
        assert runs[1].startswith("run 2 · done")
        header = str(screen.query_one("#header", Static).render())
        assert "3 runs" in header and "2 done · 1 failed · 0 open" in header
        await pilot.press("escape")
        assert not isinstance(app.screen, InstanceScreen)


async def test_an_expanded_run_shows_its_steps_and_keeps_growing(tmp_path):
    db = tmp_path / "a" / "protonous.db"
    db.parent.mkdir()
    session = Session.create("s", db=db)
    tracer = session.tracer()
    tracer.step(_step(call="add", tokens=783))
    app = MonitorApp(Engine([tmp_path]), interval=60)
    async with app.run_test() as pilot:
        screen = await _open_instance(app, pilot)
        node = screen._run_nodes[tracer.id]
        node.expand()
        await _polled(app, pilot)
        first = ["step 0   request: model x · tools: (none) · 783 tok", "         add({}) → 42"]
        assert _labels(node) == first

        tracer.step(_step("all done", tokens=90))
        tracer.end("done")
        later = session.tracer()  # a new run: goes on top
        screen.poll()
        await _polled(app, pilot)
        # these hand-built steps all send an empty request, so step 1 dropped the two
        # messages step 0 left the model having seen
        assert _labels(node) == [
            *first, "step 1   request: +0 -2 message(s) · 90 tok", "         says: all done"
        ]
        assert str(node.label).startswith(f"run {tracer.id} · done · 2 step(s)")
        assert str(node.parent.children[0].label).startswith(f"run {later.id} · open")

        tree = screen.query_one(Tree)
        tree.move_cursor(node.children[3])
        await pilot.pause()
        assert str(screen.query_one("#detail-text", Static).render()) == "says: all done"
        await pilot.press("w")
        detail = str(screen.query_one("#detail-text", Static).render())
        assert detail.startswith("model x · tools: (none)")
        assert isinstance(node.children[3].data, LineNode) and isinstance(node.data, RunNode)
    session.close()


# -- filters ---------------------------------------------------------------------------


def _filter_fixture(tmp_path):
    db = tmp_path / "a" / "protonous.db"
    db.parent.mkdir()
    old = datetime.now(UTC) - timedelta(minutes=6)
    with Session.create("s", db=db) as session:
        adder = session.tracer()
        adder.step(_step(call="add"))
        adder.end("done")
        talker = session.tracer()
        talker.step(_step("the rate limit hit us"))
        talker.end("done")
        session.tracer().step(_step(at=old))  # open and quiet
        session.tracer().error(ProviderError("down"))
    return db, adder.id, talker.id


def test_filters_narrow_runs_by_status_model_tool_and_search(tmp_path):
    from protonous.monitor.instance import Filters

    db, adder, talker = _filter_fixture(tmp_path)
    view = InstanceView(db)
    view.refresh()
    now = datetime.now(UTC)

    def matching(filters, hits=frozenset()):
        return [r for r in sorted(view.runs) if view.matches(r, filters, set(hits), now)]

    quiet, failed = adder + 2, adder + 3
    assert not Filters().active and matching(Filters()) == [adder, talker, quiet, failed]
    assert matching(Filters(status="done")) == [adder, talker]
    assert matching(Filters(status="quiet")) == [quiet]
    assert matching(Filters(status="failed")) == [failed]
    assert matching(Filters(tool="add")) == [adder]
    assert matching(Filters(model="x")) == [adder, talker, quiet]  # the failed run has no step
    assert matching(Filters(text="rate"), hits={talker}) == [talker]
    assert matching(Filters(status="done", tool="add", text="rate"), hits={talker}) == []
    assert view.choices() == (["x"], ["add"])


async def test_the_filter_bar_dims_what_does_not_match(tmp_path):
    from textual.widgets import Input, Select

    _, adder, talker = _filter_fixture(tmp_path)
    app = MonitorApp(Engine([tmp_path]), interval=60)
    async with app.run_test() as pilot:
        screen = await _open_instance(app, pilot)
        screen.query_one("#f-status", Select).value = "done"
        await pilot.pause()
        assert str(screen.query_one("#matches", Static).render()) == "2 of 4 runs match"
        dimmed = {
            run for run, node in screen._run_nodes.items()
            if any("dim" in str(span.style) for span in node.label.spans)
        }
        assert dimmed == {adder + 2, adder + 3}

        node = screen._run_nodes[talker]
        node.expand()
        await _polled(app, pilot)
        await pilot.press("slash")
        assert isinstance(app.focused, Input)
        await pilot.press(*"RATE")
        await pilot.pause(0.5)
        await _polled(app, pilot)
        assert str(screen.query_one("#matches", Static).render()) == "1 of 4 runs match"
        says = node.children[-1]
        assert "reverse" in str(says.label.spans[-1].style)  # the matching line stands out

        await pilot.press("escape")  # clears the search, back to the tree
        await pilot.pause(0.5)
        assert screen.query_one("#f-search", Input).value == "" and isinstance(app.focused, Tree)
        assert screen.filters.text == ""
        await pilot.press("escape")  # on the tree: back to the instances
        assert not isinstance(app.screen, InstanceScreen)
