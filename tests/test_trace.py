import asyncio
import sqlite3

import pytest
from fakes import REQUEST, FailingClient, ScriptedClient, agent, model_for
from pydantic import BaseModel

from protonous.client import OpenrouterConfig
from protonous.context import Message, ReasoningDetail, Role, ToolCall, Usage
from protonous.errors import NotASessionError, ProviderError, SessionExistsError
from protonous.layers import ContextWindow, SlidingWindowLayer, StaticLayer
from protonous.model import Request, Step
from protonous.tools import Tool
from protonous.trace import Session, load_session, read_changes, request_delta

SYSTEM = Message(role=Role.SYSTEM, content="sys")
CONFIG = OpenrouterConfig(model="x")


class AddArgs(BaseModel):
    a: int
    b: int


async def _add(args):
    return str(args.a + args.b)


ADD = Tool(name="add", description="Add two ints.", args=AddArgs, fn=_add)


def _setup():
    history = SlidingWindowLayer()
    history.add(Message(role=Role.USER, content="go"))
    window = ContextWindow(layers=[StaticLayer([SYSTEM]), history])
    return window, history


def _call_reply():
    return Message(
        role=Role.ASSISTANT,
        content=None,
        reasoning="adding",
        reasoning_details=(ReasoningDetail(type="reasoning.text", index=0, text="adding"),),
        tool_calls=(
            ToolCall(id="c1", function_name="add", function_arguments='{"a": 2, "b": 3}'),
            ToolCall(id="c2", function_name="nope", function_arguments="{}"),
        ),
    )


def _done(text="5"):
    return Message(role=Role.ASSISTANT, content=text)


def _count(db, sql):
    with sqlite3.connect(db) as conn:
        return conn.execute(sql).fetchone()[0]


async def test_session_run_round_trip(tmp_path):
    db = tmp_path / "t.db"
    window, history = _setup()
    with Session.create("s", {"experiment": "e1"}, db=db) as session:
        tracer = session.tracer(meta={"condition": "a", "seed": 3})
        steps, _ = await agent(
            model_for(ScriptedClient(_call_reply(), _done())), window, history, [ADD],
            tracer=tracer,
        )

    loaded = load_session("s", db=db)
    assert loaded.id == "s" and loaded.meta == {"experiment": "e1"}
    trace = loaded.runs[tracer.id]
    assert trace.meta == {"condition": "a", "seed": 3}
    assert trace.steps == steps  # lossless: requests, reasoning, tool calls, error extras
    assert trace.steps[0].tool_results[1].extras == {"error": True}
    assert trace.steps[1].request.tools == (ADD.spec,)
    assert trace.stop_reason == "done" and trace.error is None
    assert trace.started <= trace.ended


async def test_each_object_is_stored_once_per_session(tmp_path):
    db = tmp_path / "t.db"
    with Session.create("s", db=db) as session:
        for _ in range(2):
            window, history = _setup()
            await agent(
                model_for(ScriptedClient(_call_reply(), _done())), window, history, [ADD],
                tracer=session.tracer(),
            )
    # 2 runs x 2 steps, every request starting with the same system message
    assert _count(db, "SELECT count(*) FROM steps") == 4
    system = "SELECT count(*) FROM objects WHERE kind = 'message' AND data->>'content' = 'sys'"
    assert _count(db, system) == 1
    assert _count(db, "SELECT count(*) FROM objects WHERE kind = 'config'") == 1
    assert _count(db, "SELECT count(*) FROM objects WHERE kind = 'tool'") == 1

    trace = next(iter(load_session("s", db=db).runs.values()))
    first, second = trace.steps
    assert second.request.messages[0] is first.request.messages[0]  # parsed once, shared


async def test_an_edited_copy_is_a_different_message(tmp_path):
    db = tmp_path / "t.db"
    original = Message(role=Role.USER, content="secret")
    edited = original.model_copy(update={"content": "[redacted]"})  # same fields otherwise
    model = model_for(ScriptedClient(_done("a"), _done("b")))
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        for message in (original, edited):
            window = ContextWindow(layers=[StaticLayer([message])])
            tracer.step(await model.step(window))
    trace = load_session("s", db=db).runs[tracer.id]
    assert [s.request.messages[0].content for s in trace.steps] == ["secret", "[redacted]"]


async def test_a_config_change_mid_run_is_recorded(tmp_path):
    db = tmp_path / "t.db"
    window, _ = _setup()
    model = model_for(ScriptedClient(_done("a"), _done("b")))
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        tracer.step(await model.step(window))
        model.config = OpenrouterConfig(model="other")
        tracer.step(await model.step(window))
    trace = load_session("s", db=db).runs[tracer.id]
    assert [s.request.config.model for s in trace.steps] == ["x", "other"]


async def test_sessions_in_one_database_keep_their_own_objects(tmp_path):
    db = tmp_path / "t.db"
    for session_id in ("a", "b"):
        window, history = _setup()  # the same SYSTEM message object in both
        with Session.create(session_id, db=db) as session:
            await agent(
                model_for(ScriptedClient(_done())), window, history, tracer=session.tracer()
            )
    system = "SELECT count(*) FROM objects WHERE data->>'content' = 'sys'"
    assert _count(db, system) == 2
    for session_id in ("a", "b"):
        [trace] = load_session(session_id, db=db).runs.values()
        assert trace.steps[0].request.messages[0] == SYSTEM


def test_create_refuses_a_taken_id(tmp_path):
    Session.create("s", db=tmp_path / "t.db").close()
    with pytest.raises(SessionExistsError):
        Session.create("s", db=tmp_path / "t.db")


def test_open_needs_the_database_and_the_session(tmp_path):
    with pytest.raises(NotASessionError):
        Session.open("s", db=tmp_path / "missing.db")
    assert not (tmp_path / "missing.db").exists()  # opening never creates a database
    Session.create("s", db=tmp_path / "t.db").close()
    with pytest.raises(NotASessionError):
        Session.open("other", db=tmp_path / "t.db")
    with pytest.raises(NotASessionError):
        load_session("other", db=tmp_path / "t.db")


def test_runs_added_later_get_later_ids(tmp_path):
    db = tmp_path / "t.db"
    with Session.create("s", db=db) as session:
        first = session.tracer().id
    with Session.open("s", db=db) as session:
        later = [session.tracer().id, session.tracer().id]
    assert first < later[0] < later[1]
    assert list(load_session("s", db=db).runs) == [first, *later]


async def test_parallel_runs_get_distinct_ids(tmp_path):
    db = tmp_path / "t.db"
    session = Session.create("s", db=db)

    async def _one(i):
        window, history = _setup()
        await agent(
            model_for(ScriptedClient(_done(str(i)))), window, history,
            tracer=session.tracer(meta={"i": i}),
        )

    await asyncio.gather(*(_one(i) for i in range(5)))
    session.close()
    runs = load_session("s", db=db).runs
    assert len(runs) == 5
    assert sorted(t.meta["i"] for t in runs.values()) == list(range(5))


async def test_max_steps_is_recorded(tmp_path):
    db = tmp_path / "t.db"
    window, history = _setup()
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        await agent(
            model_for(ScriptedClient(_call_reply())), window, history, [ADD], max_steps=1,
            tracer=tracer,
        )
    assert load_session("s", db=db).runs[tracer.id].stop_reason == "max_steps"


async def test_recorded_steps_survive_a_later_failure(tmp_path):
    db = tmp_path / "t.db"
    window, _ = _setup()
    model = model_for(ScriptedClient(_done()))
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        with pytest.raises(RuntimeError), tracer.recording():
            tracer.step(await model.step(window))
            raise RuntimeError("the caller's own code failed")
    trace = load_session("s", db=db).runs[tracer.id]
    assert len(trace.steps) == 1 and trace.stop_reason is None
    assert trace.error is not None and trace.error.message == "the caller's own code failed"


@pytest.mark.parametrize(
    ("exc", "name"),
    [
        (ProviderError("HTTP 400: bad model", status_code=400), "ProviderError"),
        (KeyboardInterrupt(), "KeyboardInterrupt"),
        (asyncio.CancelledError(), "CancelledError"),
    ],
)
async def test_run_failure_is_recorded_and_reraised(tmp_path, exc, name):
    db = tmp_path / "t.db"
    window, history = _setup()
    with Session.create("s", db=db) as session:
        tracer = session.tracer(meta={"m": 1})
        with pytest.raises(type(exc)) as info:
            await agent(model_for(FailingClient(exc)), window, history, tracer=tracer)
    assert info.value is exc  # re-raised unchanged

    trace = load_session("s", db=db).runs[tracer.id]
    assert trace.error is not None and trace.error.type == name
    assert "Traceback" in trace.error.traceback
    assert trace.stop_reason is None and trace.ended is not None


async def test_usage_is_traced_per_step_and_summed(tmp_path):
    db = tmp_path / "t.db"
    first = Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120, cost=0.001)
    second = Usage(prompt_tokens=180, completion_tokens=10, total_tokens=190, cost=0.002)
    call = _call_reply().model_copy(update={"usage": first})
    done = _done().model_copy(update={"usage": second})

    window, history = _setup()
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        steps, _ = await agent(
            model_for(ScriptedClient(call, done)), window, history, [ADD], tracer=tracer
        )
    assert [s.usage for s in steps] == [first, second]

    loaded = load_session("s", db=db)
    trace = loaded.runs[tracer.id]
    assert [s.usage for s in trace.steps] == [first, second]
    assert trace.usage.total_tokens == 310 and trace.usage.cost == pytest.approx(0.003)
    assert loaded.usage == trace.usage


def test_unmodelled_reasoning_fields_survive_a_trace(tmp_path):
    db = tmp_path / "t.db"
    reply = Message(
        role=Role.ASSISTANT, content="ok",
        reasoning_details=(ReasoningDetail(type="reasoning.text", text="hm", provider_hint=7),),
    )
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        tracer.step(Step(request=REQUEST, assistant=reply))
    step = load_session("s", db=db).runs[tracer.id].steps[0]
    assert step.assistant.reasoning_details[0].model_extra == {"provider_hint": 7}


async def test_a_bug_in_a_tool_fails_the_run_and_is_recorded(tmp_path):
    from protonous import Toolbox

    box = Toolbox()

    @box.tool
    async def add(a: int, b: int) -> str:
        """Add."""
        raise ZeroDivisionError("oops")  # a bug, not a ToolError

    db = tmp_path / "t.db"
    window, history = _setup()
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        with pytest.raises(ZeroDivisionError):
            await agent(model_for(ScriptedClient(_call_reply())), window, history, box, tracer=tracer)
    trace = load_session("s", db=db).runs[tracer.id]
    assert trace.error.type == "ZeroDivisionError" and trace.steps == []


# -- request deltas ------------------------------------------------------------------


def _user(text):
    return Message(role=Role.USER, content=text)


def _step(messages, reply="ok", *, config=CONFIG, tools=()):
    return Step(
        request=Request(messages=tuple(messages), config=config, tools=tools),
        assistant=_done(reply),
    )


def test_the_first_delta_is_the_whole_request():
    step = _step([SYSTEM, _user("go")], tools=(ADD.spec,))
    delta = request_delta(step)
    assert delta.added == (SYSTEM, step.request.messages[1]) and delta.removed == ()
    assert delta.config == CONFIG and delta.tools == (ADD.spec,)


async def test_a_loop_that_only_appends_has_empty_deltas():
    window, history = _setup()
    steps, _ = await agent(
        model_for(ScriptedClient(_call_reply(), _call_reply(), _done())), window, history, [ADD]
    )
    deltas = [request_delta(s, steps[i - 1] if i else None) for i, s in enumerate(steps)]
    assert not deltas[0].empty and all(d.empty for d in deltas[1:])


def test_an_eviction_shows_as_removed_messages():
    first = _step([SYSTEM, _user("a")], reply="ra")
    # the loop appended first's reply and a new question, then evicted the oldest turn
    second = _step([SYSTEM, first.assistant, _user("b")])
    delta = request_delta(second, first)
    assert [m.content for m in delta.added] == ["b"]
    assert [m.content for m in delta.removed] == ["a"]


def test_a_rebuilt_message_with_the_same_text_is_no_change():
    first = _step([SYSTEM, Message(role=Role.SYSTEM, content="state: 1")])
    same = Message(role=Role.SYSTEM, content="state: 1")  # a new object, a new timestamp
    assert same != first.request.messages[1]
    assert request_delta(_step([SYSTEM, same, first.assistant]), first).empty
    changed = Message(role=Role.SYSTEM, content="state: 2")
    delta = request_delta(_step([SYSTEM, changed, first.assistant]), first)
    assert delta.added == (changed,) and [m.content for m in delta.removed] == ["state: 1"]


def test_repeated_text_counts_each_time():
    hi = _user("hi")
    first = _step([hi])
    second = _step([hi, first.assistant, _user("hi")])  # the user said it again
    assert [m.content for m in request_delta(second, first).added] == ["hi"]


def test_config_and_tools_show_only_when_they_change():
    first = _step([SYSTEM], tools=(ADD.spec,))
    same = _step([SYSTEM, first.assistant], tools=(ADD.spec,))
    assert request_delta(same, first).empty
    other = _step([SYSTEM, first.assistant], config=OpenrouterConfig(model="y"), tools=())
    delta = request_delta(other, first)
    assert delta.config.model == "y" and delta.tools == () and not delta.added


async def test_a_loaded_trace_has_its_deltas(tmp_path):
    db = tmp_path / "t.db"
    window, history = _setup()
    with Session.create("s", db=db) as session:
        tracer = session.tracer()
        steps, _ = await agent(
            model_for(ScriptedClient(_call_reply(), _done())), window, history, [ADD],
            tracer=tracer,
        )
    trace = load_session("s", db=db).runs[tracer.id]
    assert trace.deltas == [request_delta(steps[0]), request_delta(steps[1], steps[0])]


# -- reading changes -------------------------------------------------------------------


def _used(tokens):
    return _done().model_copy(update={"usage": Usage(total_tokens=tokens, cost=tokens / 1000)})


async def test_read_changes_follows_runs_and_steps_across_sessions(tmp_path):
    db = tmp_path / "t.db"
    model = model_for(ScriptedClient(_used(10), _used(20), _used(5)))
    window, _ = _setup()
    a = Session.create("a", db=db)
    first = a.tracer()
    first.step(await model.step(window))

    changes = read_changes(db=db)
    assert [(r.id, r.status) for r in changes.runs] == [(first.id, "open")]
    assert [s.usage.total_tokens for s in changes.steps] == [10]
    assert changes.cursor.open == (first.id,)

    first.step(await model.step(window))
    first.end("done")
    with Session.create("b", db=db) as b:
        second = b.tracer()
        with pytest.raises(ProviderError), second.recording():
            raise ProviderError("down")
        b.tracer().step(await model.step(window))  # a third run, left open
    a.close()

    later = read_changes(changes.cursor, db=db)
    assert [(r.id, r.session, r.status) for r in later.runs] == [
        (first.id, "a", "done"),  # re-read because it was open
        (second.id, "b", "failed"),
        (second.id + 1, "b", "open"),
    ]
    assert [s.usage.total_tokens for s in later.steps] == [20, 5]
    assert later.cursor.open == (second.id + 1,)

    nothing = read_changes(later.cursor, db=db)
    assert [r.id for r in nothing.runs] == [second.id + 1] and nothing.steps == ()
    assert nothing.cursor.run == later.cursor.run  # re-reading open runs never moves it back
    assert nothing.cursor.step == later.cursor.step


def test_read_changes_of_an_empty_database(tmp_path):
    Session.create("s", db=tmp_path / "t.db").close()
    changes = read_changes(db=tmp_path / "t.db")
    assert changes.runs == () and changes.steps == () and not changes.reset
    assert changes.cursor.database is not None and changes.cursor.run == changes.cursor.step == 0


def test_a_cursor_from_another_database_starts_over(tmp_path):
    for name, sessions in (("a.db", 3), ("b.db", 1)):
        for i in range(sessions):
            with Session.create(f"s{i}", db=tmp_path / name) as session:
                session.tracer().end("done")
    cursor = read_changes(db=tmp_path / "a.db").cursor
    changes = read_changes(cursor, db=tmp_path / "b.db")
    assert changes.reset and [r.id for r in changes.runs] == [1]
    assert not read_changes(changes.cursor, db=tmp_path / "b.db").reset


# -- searching runs --------------------------------------------------------------------


async def test_search_finds_runs_by_what_their_messages_say(tmp_path):
    from protonous.trace import search_runs

    db = tmp_path / "t.db"
    shared_system = Message(role=Role.SYSTEM, content="You are careful about RATE limits.")
    with Session.create("s", db=db) as session:
        runs = {}
        for name, user, reply in (
            ("reply", "go", Message(role=Role.ASSISTANT, content="I hit a rate limit")),
            ("reasoning", "go", Message(role=Role.ASSISTANT, content="ok", reasoning="the Rate is fine")),
            ("user", "please mind the rate", Message(role=Role.ASSISTANT, content="ok")),
            ("call", "go", _call_reply()),  # add({"a": 2, "b": 3}) and nope({})
            ("Turkish", "İSTANBUL'da", Message(role=Role.ASSISTANT, content="ok")),
            ("none", "go", Message(role=Role.ASSISTANT, content="nothing here")),
        ):
            window = ContextWindow(layers=[StaticLayer([shared_system, _user(user)])])
            tracer = session.tracer(meta={"name": name})
            step = await model_for(ScriptedClient(reply)).step(window, [ADD])
            tracer.step(step)
            runs[name] = tracer.id

    def found(text):
        return {name for name, run in runs.items() if run in search_runs(text, db=db)}

    assert found("rate") == {"reply", "reasoning", "user"}  # not via the system prompt
    assert found('"b": 3') == {"call"}  # tool call arguments
    assert found("nope") == {"call"}  # a called tool's name
    assert found("Error: unknown tool") == {"call"}  # a tool result
    assert found("istanbul") == {"Turkish"}  # İ folds to i, not only ASCII
    assert found("ıstanbul'DA") == {"Turkish"}  # dotless ı too
    assert found("absent") == set() and found("") == set()
