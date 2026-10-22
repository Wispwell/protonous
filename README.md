# protonous

A lightweight agent framework over OpenRouter: typed context, one provider layer, traced runs, and a loop you write yourself.

```bash
pip install "protonous @ git+https://github.com/Wispwell/protonous"         # where agents run
pip install "protonous[cli] @ git+https://github.com/Wispwell/protonous"    # where you watch them
```

```python
import protonous

tools = protonous.Toolbox()

@tools.tool
async def add(a: float, b: float) -> str:
    """Add two numbers."""
    return str(a + b)

client = protonous.OpenrouterClient(protonous.get_settings())
model = protonous.Model(client, protonous.OpenrouterConfig(model="..."))
history = protonous.SlidingWindowLayer()
history.add(protonous.Message(role=protonous.Role.USER, content="Compute (17 + 25) * 3."))
window = protonous.ContextWindow(layers=[protonous.StaticLayer([system_prompt]), history])
tracer = protonous.Session.create("demo").tracer()   # traces go to ./protonous.db

with tracer.recording():
    for _ in range(20):
        step = await model.step(window, tools)   # one streamed call + its tool calls
        tracer.step(step)
        history.extend(step.messages)
        if not step.tool_results:
            break
    tracer.end("done")
```

```bash
protonous replay demo          # one session as text
protonous                      # the monitor: every instance, live
```

```
run 1 · done · 4 step(s) · 3,541 tokens (3,330 in, 211 out) · $0.0004
  [0] request: +2 -0 message(s) · model ~anthropic/claude-haiku-latest · tools: add
  [0] add({"a": 17, "b": 25}) → 42.0
  [1] add({"a": 42, "b": 42}) → 84.0
  [2] add({"a": 84, "b": 42}) → 126.0
  [3] says: (17 + 25) * 3 = **126**
```

- **Your loop, built from the model's calls**: `model.call`, `model.step` and
  `model.stream`. When to stop,
  what goes into the window and when to trim it are yours to decide, so a long
  autonomous task and a chat with many short turns can manage inference differently.
- **Context in layers**: static rules, a single refreshed state message, a sliding
  history that never splits a tool call from its result.
- **Native tool calling**: decorate a typed async function to add it to an agent's
  `Toolbox`. The model's mistakes and failures a tool reports with `ToolError` come
  back to it as tool results; bugs in tool code fail the run loudly instead.
- **Streaming throughout**: every call streams; `model.stream()` is an async iterator
  for live UIs, and a stream that fails or is stopped never returns half a reply.
- **Reasoning round-trip**: reasoning is sent back to the provider across tool turns
  and kept in full in every trace.
- **Usage per turn**: the provider-reported tokens and cost of every step, summed per
  run and session.
- **Traces**: every step's full request and reply in one SQLite file, each message
  stored once per session; failures recorded with their tracebacks. Read them back
  whole, as changes since a cursor, or by searching what the messages say.
- **A monitor, outside the framework**: `protonous[cli]` adds a terminal UI that finds
  the trace databases under the paths you give it and watches them all, read-only:
  every instance at a glance, then any instance's sessions, runs and steps, live,
  with filters. Instances install the framework alone.

## Docs

- [Context](docs/context.md): messages, layers, the window, reasoning
- [Tools](docs/tools.md): defining tools, what the model sees when they fail
- [Model and the agent loop](docs/model.md): `call`, `step`, `stream`, writing the loop, caching
- [Sessions and traces](docs/sessions.md): the database, what a trace holds, loading, changes, search
- [Errors](docs/errors.md): the hierarchy and the one handler
- [CLI and monitor](docs/cli.md): the monitor, finding instances, `protonous replay`
- [Development](docs/development.md): setup, tests, layout, conventions

`examples/demo.py` runs everything end to end.

## License

Apache-2.0
