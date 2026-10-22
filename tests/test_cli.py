from fakes import REQUEST

from protonous.context import Message, Role, ToolCall, Usage
from protonous.errors import ProviderError
from protonous.model import Step
from protonous.monitor.cli import main
from protonous.trace import Session

DB = "t.db"


def _session(root):
    session = Session.create("s1", {"experiment": "e1"}, db=root / DB)
    tracer = session.tracer(meta={"task": "add"})
    call = Message(
        role=Role.ASSISTANT,
        content=None,
        usage=Usage(prompt_tokens=1200, completion_tokens=34, total_tokens=1234, cost=0.0021),
        reasoning="I should\nadd these",
        tool_calls=(
            ToolCall(id="c1", function_name="add", function_arguments='{"a":1,"b":2}'),
            ToolCall(id="c2", function_name="nope", function_arguments="{}"),
        ),
    )
    results = (
        Message(role=Role.TOOL, content="3", tool_call_id="c1"),
        Message(role=Role.TOOL, content="Error: unknown tool", tool_call_id="c2",
                extras={"error": True}),
    )
    first = Step(request=REQUEST, assistant=call, tool_results=results)
    tracer.step(first)
    # the loop appended the first step, then refreshed a state message
    window = (Message(role=Role.SYSTEM, content="state: 2"), *first.messages)
    request = REQUEST.model_copy(update={"messages": window})
    tracer.step(Step(request=request, assistant=Message(role=Role.ASSISTANT, content="x" * 500)))
    session.tracer().error(ProviderError("HTTP 400: bad model", status_code=400))
    session.close()


def test_replay_prints_runs_and_events(tmp_path, capsys):
    _session(tmp_path)
    assert main(["replay", "s1", "--db", str(tmp_path / DB)]) == 0
    out = capsys.readouterr().out
    assert "session s1" in out and "2 run(s)" in out
    assert 'meta: {"experiment": "e1"}' in out
    assert "run 1 · unfinished · 2 step(s) · 1,234 tokens (1,200 in, 34 out) · $0.0021" in out
    assert "session s1 · " in out and "2 run(s) · 1,234 tokens" in out
    assert "run 2 · ERROR ProviderError: HTTP 400: bad model · 0 step(s)\n" in out + "\n"
    assert '  meta: {"task": "add"}' in out
    assert "  [0] thinks: I should add these" in out  # flattened to one line, indent kept
    assert '  [0] add({"a":1,"b":2}) → 3' in out
    assert "  [0] nope({}) ✗ Error: unknown tool" in out
    assert "Traceback" not in out
    assert "  [0] request: model x · tools: (none)" in out
    assert "  [1] request: +1 -0 message(s)" in out
    assert "  [1]   + system: state: 2" not in out  # message lists only with --full
    says = next(line for line in out.splitlines() if "[1] says:" in line)
    assert len(says) == 160 and says.endswith("…")


def test_replay_full_does_not_cut_and_shows_tracebacks(tmp_path, capsys):
    _session(tmp_path)
    main(["replay", "s1", "--db", str(tmp_path / DB), "--full"])
    out = capsys.readouterr().out
    assert "x" * 500 in out
    assert "  [1]   + system: state: 2" in out
    assert "  Traceback" in out or "  protonous.errors.ProviderError" in out


def test_replay_missing_session_or_database(tmp_path, capsys):
    _session(tmp_path)
    assert main(["replay", "nope", "--db", str(tmp_path / DB)]) == 1
    assert "no session 'nope'" in capsys.readouterr().err
    assert main(["replay", "s1", "--db", str(tmp_path / "missing.db")]) == 1
    assert "no trace database" in capsys.readouterr().err
