import multiprocessing
import sqlite3
from concurrent.futures import ProcessPoolExecutor

import pytest

from protonous.errors import NotASessionError, SessionExistsError, TraceFormatError
from protonous.store import SCHEMA_VERSION, Store, content_hash


def _raw(path):
    return sqlite3.connect(path)


def test_a_new_database_gets_the_schema_in_wal_mode(tmp_path):
    Store.open(tmp_path / "t.db").close()
    with _raw(tmp_path / "t.db") as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"sessions", "runs", "steps", "objects", "info"}


def test_each_database_gets_its_own_id(tmp_path):
    with Store.open(tmp_path / "a.db") as a, Store.open(tmp_path / "b.db") as b:
        first, second = a.id, b.id
    assert len(first) == 32 and first != second
    with Store.open(tmp_path / "a.db", readonly=True) as again:
        assert again.id == first


def test_a_newer_schema_is_refused(tmp_path):
    Store.open(tmp_path / "t.db").close()
    with _raw(tmp_path / "t.db") as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    for readonly in (False, True):
        with pytest.raises(TraceFormatError, match="newer"):
            Store.open(tmp_path / "t.db", readonly=readonly)


def test_other_files_are_not_taken_for_trace_databases(tmp_path):
    with _raw(tmp_path / "app.db") as conn:
        conn.execute("CREATE TABLE users (id INTEGER)")
    with pytest.raises(TraceFormatError):
        Store.open(tmp_path / "app.db")
    (tmp_path / "notes.db").write_text("not sqlite at all, " * 100)
    with pytest.raises(TraceFormatError):
        Store.open(tmp_path / "notes.db")


def test_read_only_means_read_only(tmp_path):
    with pytest.raises(NotASessionError):
        Store.open(tmp_path / "missing.db", readonly=True)
    assert not (tmp_path / "missing.db").exists()
    Store.open(tmp_path / "t.db").close()
    with Store.open(tmp_path / "t.db", readonly=True) as store, pytest.raises(sqlite3.OperationalError):
        store.add_session("s", {})


def test_session_ids_are_unique(tmp_path):
    with Store.open(tmp_path / "t.db") as store:
        store.add_session("s", {"meta": {}})
        with pytest.raises(SessionExistsError):
            store.add_session("s", {"meta": {}})


def test_objects_are_stored_once_per_session(tmp_path):
    doc = {"role": "system", "content": "sys"}
    h = content_hash("message", doc)
    with Store.open(tmp_path / "t.db") as store:
        for session in ("a", "b"):
            store.add_session(session, {})
            run = store.add_run(session, {})
            store.add_step(session, run, 0, {"m": h}, {h: ("message", doc)})
            store.add_step(session, run, 1, {"m": h}, {h: ("message", doc)})
        assert store.objects("a", [h, h]) == {h: ("message", doc)}
    with _raw(tmp_path / "t.db") as conn:
        assert conn.execute("SELECT session, count(*) FROM objects GROUP BY session").fetchall() == [
            ("a", 1),
            ("b", 1),
        ]


def test_content_hash_ignores_key_order_but_not_kind():
    assert content_hash("message", {"a": 1, "b": 2}) == content_hash("message", {"b": 2, "a": 1})
    assert content_hash("message", {"a": 1}) != content_hash("config", {"a": 1})


def test_update_run_merges_into_the_document(tmp_path):
    with Store.open(tmp_path / "t.db") as store:
        store.add_session("s", {})
        run = store.add_run("s", {"meta": {"k": 1}, "started": "t0"})
        store.update_run(run, {"ended": "t1", "stop_reason": "done"})
        assert store.runs("s") == [(run, {"meta": {"k": 1}, "started": "t0", "ended": "t1", "stop_reason": "done"})]


def _write_runs(path, worker, runs=4, steps=10):
    """One process: open the shared database (racing the others to create it), add
    runs and steps, all sharing one object."""
    doc = {"role": "system", "content": "shared"}
    h = content_hash("message", doc)
    with Store.open(path) as store:
        ids = []
        for r in range(runs):
            run = store.add_run("s", {"meta": {"worker": worker, "r": r}})
            for i in range(steps):
                store.add_step("s", run, i, {"m": h}, {h: ("message", doc)})
            ids.append(run)
    return ids


def test_parallel_processes_share_one_database(tmp_path):
    path = tmp_path / "shared.db"
    with Store.open(path) as store:  # the session exists before the workers start
        store.add_session("s", {})
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=context) as pool:
        results = list(pool.map(_write_runs, [path] * 8, range(8)))
    ids = [run for worker in results for run in worker]
    assert len(set(ids)) == len(ids) == 32
    with _raw(path) as conn:
        assert conn.execute("SELECT count(*) FROM steps").fetchone()[0] == 320
        assert conn.execute("SELECT count(*) FROM objects").fetchone()[0] == 1


def _create_and_write(path, worker):
    with Store.open(path) as store:
        store.add_session(f"s{worker}", {})
        return store.add_run(f"s{worker}", {})


def test_processes_racing_to_create_a_database(tmp_path):
    path = tmp_path / "fresh.db"
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=8, mp_context=context) as pool:
        ids = list(pool.map(_create_and_write, [path] * 8, range(8)))
    assert len(set(ids)) == 8


def _read_only(directory):
    """Make `directory` and its files read-only, like a read-only mount; returns a
    function that undoes it."""
    import os
    import stat

    files = [p for p in directory.iterdir() if p.is_file()]
    for f in files:
        os.chmod(f, stat.S_IRUSR)
    os.chmod(directory, stat.S_IRUSR | stat.S_IXUSR)

    def undo():
        os.chmod(directory, stat.S_IRWXU)
        for f in files:
            os.chmod(f, stat.S_IRUSR | stat.S_IWUSR)

    return undo


def test_an_idle_database_reads_from_a_read_only_directory(tmp_path):
    with Store.open(tmp_path / "t.db") as store:
        store.add_session("s", {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.db"]  # the writer cleaned up
    undo = _read_only(tmp_path)
    try:
        with Store.open(tmp_path / "t.db", readonly=True) as store:
            assert store.counts()["sessions"] == 1
    finally:
        undo()


def test_a_live_database_reads_from_a_read_only_directory(tmp_path):
    with Store.open(tmp_path / "t.db") as writer:
        writer.add_session("s", {})
        undo = _read_only(tmp_path)
        try:
            with Store.open(tmp_path / "t.db", readonly=True) as store:
                assert store.counts()["sessions"] == 1
        finally:
            undo()


def test_a_database_without_an_id_is_reported_clearly(tmp_path):
    Store.open(tmp_path / "t.db").close()
    with _raw(tmp_path / "t.db") as conn:
        conn.execute("DROP TABLE info")  # as written before databases had ids
    with Store.open(tmp_path / "t.db", readonly=True) as store, pytest.raises(
        TraceFormatError, match="no database id"
    ):
        _ = store.id


def test_fold_ignores_case_and_accents():
    from protonous.store import fold

    assert fold("İSTANBUL") == fold("istanbul") == fold("ıstanbul") == "istanbul"
    assert fold("Şehir Çiçek Göl Ünlü Dağ") == "sehir cicek gol unlu dag"
