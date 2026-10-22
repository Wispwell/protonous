import sqlite3

import pytest

from protonous import ConfigurationError, Session
from protonous.monitor import config
from protonous.monitor.cli import main
from protonous.monitor.discovery import Discovery
from protonous.monitor.engine import Engine


@pytest.fixture(autouse=True)
def config_dir(tmp_path, monkeypatch):
    """Every test gets its own config directory, never the user's."""
    directory = tmp_path / "config"
    monkeypatch.setenv(config.CONFIG_DIR_ENV, str(directory))
    return directory


def _instance(path, sessions=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(sessions):
        with Session.create(f"s{i}", db=path) as session:
            session.tracer().end("done")
    return path


# -- config ----------------------------------------------------------------------------


def test_paths_are_saved_absolute_and_once(tmp_path, monkeypatch, config_dir):
    monkeypatch.chdir(tmp_path)
    assert config.load().paths == []
    assert config.add_path("traces") is True
    assert config.add_path(tmp_path / "traces") is False  # the same path, spelled differently
    assert config.load().paths == [(tmp_path / "traces").resolve()]
    assert (config_dir / "monitor.json").is_file()
    assert config.remove_path("traces") is True and config.remove_path("traces") is False
    assert config.load().paths == []


def test_a_broken_config_is_reported(config_dir):
    config_dir.mkdir()
    (config_dir / "monitor.json").write_text('{"paths": 3}')
    with pytest.raises(ConfigurationError, match="monitor.json"):
        config.load()


def test_without_the_override_the_platform_directory_is_used(monkeypatch):
    monkeypatch.delenv(config.CONFIG_DIR_ENV)
    path = config.config_path()
    assert path.name == "monitor.json" and "protonous" in path.parts


# -- discovery -------------------------------------------------------------------------


def test_discovery_finds_trace_databases_and_skips_other_files(tmp_path):
    root = tmp_path / "traces"
    _instance(root / "run-a" / "protonous.db")
    _instance(root / "deep" / "run-b" / "exp1.db")
    with sqlite3.connect(root / "app.db") as conn:  # SQLite, but not ours
        conn.execute("CREATE TABLE users (id INTEGER)")
    (root / "notes.db").write_text("not SQLite at all")

    found = Discovery([root]).scan()
    assert [(i.name, i.path.name) for i in found] == [
        ("deep/run-b/exp1", "exp1.db"),
        ("run-a", "protonous.db"),
    ]


def test_overlapping_search_paths_find_each_database_once(tmp_path):
    db = _instance(tmp_path / "traces" / "a" / "protonous.db")
    found = Discovery([tmp_path / "traces", tmp_path / "traces" / "a", db]).scan()
    assert len(found) == 1 and found[0].name == "a"  # named by the first path that found it


def test_a_search_path_can_be_a_database_file(tmp_path):
    db = _instance(tmp_path / "exp1.db")
    [instance] = Discovery([db]).scan()
    assert instance.name == "exp1" and instance.path == db.resolve()


def test_clashing_names_fall_back_to_the_full_path(tmp_path):
    first = _instance(tmp_path / "one" / "a" / "protonous.db")
    second = _instance(tmp_path / "two" / "a" / "protonous.db")
    found = Discovery([tmp_path / "one", tmp_path / "two"]).scan()
    assert sorted(i.name for i in found) == sorted([str(first.resolve()), str(second.resolve())])


def test_missing_search_paths_are_reported_not_fatal(tmp_path):
    _instance(tmp_path / "traces" / "a" / "protonous.db")
    discovery = Discovery([tmp_path / "gone", tmp_path / "traces"])
    assert discovery.missing() == [tmp_path / "gone"]
    assert len(discovery.scan()) == 1


def test_files_are_checked_again_only_when_they_change(tmp_path, monkeypatch):
    from protonous.monitor import discovery as module

    root = tmp_path / "traces"
    _instance(root / "a" / "protonous.db")
    (root / "notes.db").write_text("not SQLite")
    checks = []
    real = module._check
    monkeypatch.setattr(module, "_check", lambda path: checks.append(path.name) or real(path))

    scanner = Discovery([root])
    scanner.scan()
    scanner.scan()
    assert sorted(checks) == ["notes.db", "protonous.db"]  # once each, not per scan
    (root / "notes.db").write_text("still not SQLite, but changed")
    scanner.scan()
    assert sorted(checks) == ["notes.db", "notes.db", "protonous.db"]


def test_a_database_created_after_a_scan_is_found_by_the_next(tmp_path):
    root = tmp_path / "traces"
    root.mkdir()
    scanner = Discovery([root])
    assert scanner.scan() == []
    _instance(root / "late" / "protonous.db")
    assert [i.name for i in scanner.scan()] == ["late"]


# -- commands --------------------------------------------------------------------------


def test_paths_commands(tmp_path, capsys, config_dir):
    assert main(["paths", "list"]) == 0
    out = capsys.readouterr().out
    assert f"config: {config_dir / 'monitor.json'}" in out and "no saved paths" in out

    assert main(["paths", "add", str(tmp_path / "later")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("added: ") and out.rstrip().endswith("(doesn't exist yet)")
    assert main(["paths", "add", str(tmp_path / "later")]) == 0
    assert "already saved" in capsys.readouterr().out
    main(["paths", "list"])
    assert f"{(tmp_path / 'later').resolve()}  (not found)" in capsys.readouterr().out
    assert main(["paths", "remove", str(tmp_path / "later")]) == 0
    assert main(["paths", "remove", str(tmp_path / "later")]) == 1


def test_instances_uses_the_saved_paths(tmp_path, capsys):
    _instance(tmp_path / "traces" / "run-a" / "protonous.db", sessions=2)
    assert main(["instances"]) == 1
    assert "no search paths" in capsys.readouterr().err

    main(["paths", "add", str(tmp_path / "traces")])
    main(["paths", "add", str(tmp_path / "gone")])
    capsys.readouterr()
    assert main(["instances"]) == 0
    captured = capsys.readouterr()
    assert "not found:" in captured.err
    assert "1 instance(s) under 2 search path(s)" in captured.out
    line = captured.out.splitlines()[1]
    assert line.startswith("run-a  2 done · 0 failed · 0 open · written ")
    assert line.endswith("protonous.db")


def test_instances_path_overrides_the_saved_list_without_saving(tmp_path, capsys):
    _instance(tmp_path / "saved" / "a" / "protonous.db")
    _instance(tmp_path / "once" / "b" / "protonous.db")
    main(["paths", "add", str(tmp_path / "saved")])
    capsys.readouterr()
    assert main(["instances", "--path", str(tmp_path / "once")]) == 0
    out = capsys.readouterr().out
    assert "b  " in out and "a  " not in out
    assert config.load().paths == [(tmp_path / "saved").resolve()]


# -- engine ----------------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _usage_step(tokens):
    from fakes import REQUEST

    from protonous import Message, Role, Step, Usage

    reply = Message(role=Role.ASSISTANT, content="ok", usage=Usage(total_tokens=tokens, cost=tokens / 1000))
    return Step(request=REQUEST, assistant=reply)


def test_a_summary_counts_runs_by_status_and_sums_usage(tmp_path):
    db = tmp_path / "traces" / "a" / "protonous.db"
    db.parent.mkdir(parents=True)
    with Session.create("one", db=db) as session:
        done = session.tracer()
        done.step(_usage_step(100))
        done.end("done")
        session.tracer().error(RuntimeError("boom"))
    with Session.create("two", db=db) as session:
        session.tracer().step(_usage_step(50))  # left open
    [summary] = Engine([tmp_path / "traces"]).poll()
    assert (summary.done, summary.failed, summary.open) == (1, 1, 1)
    assert summary.usage.total_tokens == 150 and summary.usage.cost == pytest.approx(0.15)
    assert summary.last_write is not None and summary.error is None


def test_polls_pick_up_what_changed(tmp_path):
    db = tmp_path / "a" / "protonous.db"
    db.parent.mkdir()
    session = Session.create("s", db=db)
    tracer = session.tracer()
    tracer.step(_usage_step(10))
    engine = Engine([tmp_path])
    [first] = engine.poll()
    assert (first.done, first.open, first.usage.total_tokens) == (0, 1, 10)

    tracer.step(_usage_step(5))
    tracer.end("done")
    session.tracer()  # another run starts
    [second] = engine.poll()
    assert (second.done, second.open, second.usage.total_tokens) == (1, 1, 15)
    session.close()


def test_an_unchanged_database_is_not_read_again(tmp_path, monkeypatch):
    from protonous.monitor import engine as module

    _instance(tmp_path / "a" / "protonous.db")
    reads = []
    real = module.read_changes
    monkeypatch.setattr(module, "read_changes", lambda *a, **k: reads.append(1) or real(*a, **k))
    engine = Engine([tmp_path])
    for _ in range(3):
        engine.poll()
    # the first read can create -wal/-shm next to an idle database, which counts as a
    # change once; after that, nothing is read
    assert len(reads) <= 2
    before = len(reads)
    engine.poll()
    assert len(reads) == before


def test_new_instances_appear_on_rescan_or_refresh(tmp_path):
    clock = Clock()
    _instance(tmp_path / "a" / "protonous.db")
    engine = Engine([tmp_path], rescan_every=10, clock=clock)
    assert [s.instance.name for s in engine.poll()] == ["a"]
    _instance(tmp_path / "b" / "protonous.db")
    clock.now = 5
    assert [s.instance.name for s in engine.poll()] == ["a"]  # not yet rescanned
    clock.now = 10
    assert [s.instance.name for s in engine.poll()] == ["a", "b"]
    _instance(tmp_path / "c" / "protonous.db")
    engine.refresh()
    assert [s.instance.name for s in engine.poll()] == ["a", "b", "c"]


def test_a_replaced_database_starts_over(tmp_path):
    db = _instance(tmp_path / "a" / "protonous.db", sessions=3)
    engine = Engine([tmp_path], rescan_every=0)
    assert engine.poll()[0].done == 3
    for f in db.parent.iterdir():
        f.unlink()
    _instance(db, sessions=1)  # a new file at the same path: run ids start over
    assert engine.poll()[0].done == 1


def test_an_unreadable_database_reports_its_error_and_keeps_its_counts(tmp_path, monkeypatch):
    from protonous.monitor import engine as module

    db = _instance(tmp_path / "a" / "protonous.db")
    engine = Engine([tmp_path])
    assert engine.poll()[0].done == 1

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(module, "read_changes", fail)
    with Session.open("s0", db=db) as session:
        session.tracer().end("done")
    [summary] = engine.poll()
    assert summary.done == 1 and summary.error == "OperationalError: database is locked"
    monkeypatch.undo()
    [summary] = engine.poll()  # retried, since the failed read wasn't recorded
    assert summary.done == 2 and summary.error is None


def test_reading_an_idle_database_is_not_a_write(tmp_path):
    import os
    import time

    db = _instance(tmp_path / "a" / "protonous.db")
    hour_ago = time.time() - 3600
    os.utime(db, (hour_ago, hour_ago))
    engine = Engine([tmp_path])
    engine.poll()  # the read-only open leaves an empty WAL file behind
    [summary] = engine.poll()
    assert summary.last_write.timestamp() == pytest.approx(hour_ago, abs=1)


def test_the_monitor_needs_search_paths(capsys):
    assert main([]) == 1
    assert "no search paths" in capsys.readouterr().err
