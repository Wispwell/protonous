import sqlite3

import pytest

from protonous import ConfigurationError, Session
from protonous.monitor import config
from protonous.monitor.cli import main
from protonous.monitor.discovery import Discovery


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
    assert line.startswith("run-a  2 session(s) · 2 run(s) · 0 step(s) · ")
    assert "written " in line and line.endswith("protonous.db")


def test_instances_path_overrides_the_saved_list_without_saving(tmp_path, capsys):
    _instance(tmp_path / "saved" / "a" / "protonous.db")
    _instance(tmp_path / "once" / "b" / "protonous.db")
    main(["paths", "add", str(tmp_path / "saved")])
    capsys.readouterr()
    assert main(["instances", "--path", str(tmp_path / "once")]) == 0
    out = capsys.readouterr().out
    assert "b  " in out and "a  " not in out
    assert config.load().paths == [(tmp_path / "saved").resolve()]
