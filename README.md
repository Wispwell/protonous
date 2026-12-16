# protonous

A lightweight agent framework over OpenRouter: typed context, one provider layer, and a loop you write yourself.

```bash
pip install "protonous @ git+https://github.com/Wispwell/protonous"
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

for _ in range(20):
    step = await model.step(window, tools)   # one streamed call + its tool calls
    history.extend(step.messages)
    if not step.tool_results:
        break
print(step.assistant.content)                # (17 + 25) * 3 = **126**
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
- **Reasoning round-trip**: reasoning is sent back to the provider across tool turns,
  exactly as received.
- **Usage per turn**: the provider-reported tokens and cost of every step; usages add
  up with `+`.
- **System 1 decision models**: `DecisionModel.decide(window, questions)` answers
  typed questions (`Choice`, `Score`, `Noul`) about the same window in one
  non-generating call, with a probability for every option.
- **Nothing hidden, nothing kept for you**: each `Step` carries the exact request it
  sent. What to log, store or trace is up to the project using protonous.

## Docs

- [Context](docs/context.md): messages, layers, the window, reasoning
- [Tools](docs/tools.md): defining tools, what the model sees when they fail
- [Model and the agent loop](docs/model.md): `call`, `step`, `stream`, writing the loop, caching
- [Decision models](docs/decisions.md): System 1 questions, answers, the window as state
- [Errors](docs/errors.md): the hierarchy, and who handles what
- [Development](docs/development.md): setup, tests, layout, conventions

`examples/demo.py` runs everything end to end; `examples/decision_loop.py` runs a
decision model as the policy of a loop.

## License

Apache-2.0
