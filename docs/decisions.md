# Decision models (System 1)

A decision model doesn't write a reply. It reads a state once and answers typed
questions about it in one pass, with a probability for every option. That makes it
fast and cheap (one output token), and its uncertainty is explicit. OpenRouter lists
them with `GET /api/v1/models?output_modalities=decisions`, and serves them at
`POST /api/v1/decisions`.

```python
dm = DecisionModel(OpenrouterClient(get_settings()), DecisionConfig(model="liquid/d1.3"))

decision = await dm.decide(window, {
    "move": Choice(
        instructions="The robot's next move.",
        criteria={"LEFT": "through the door", "FORWARD": "straight ahead"},
    ),
    "risk": Score(instructions="Risk of going forward.", levels=("low", "mid", "high")),
    "blocked": Noul(instructions="Is the way ahead blocked?"),
})

decision.answers["move"].choice          # "LEFT"
decision.answers["move"].probabilities   # {"LEFT": 0.98, "FORWARD": 0.02}
decision.answers["risk"].score           # 1.93: expected level, 0-based
decision.answers["blocked"].noul         # 0.99: p(yes)
decision.usage.cost
```

`DecisionModel` uses the same `OpenrouterClient` as `Model`: one connection, one key,
the same retries and errors.

## Questions

Questions are a map from name to question; the answers come back under the same
names. Every question is answered in the same call.

| Question | Asks | Fields |
|---|---|---|
| `Choice` | pick one option | `instructions`, `criteria`: option → what it means (2–255 options) |
| `Score` | place the state on ordered levels | `instructions`, `levels`: names, lowest first (2–10) |
| `Noul` | yes or no | `instructions` |

`decide()` checks the questions before sending: no questions, an empty name, too few
or too many options or levels, or a repeated level raise `ConfigurationError`.

## Answers

Each kind of question has its own kind of answer, because the provider answers each
differently.

| Answer | Fields |
|---|---|
| `ChoiceAnswer` | `choice` (the picked option), `probabilities` (option → p), `confidence` (the provider's confidence in the pick) |
| `ScoreAnswer` | `score` (expected level as a 0-based index: 1.9 is near the third level), `probabilities` (level name → p), `confidence` (as for choice) |

`confidence` is reported by the provider, not computed by protonous: it is close to
the pick's probability, but not always equal to it (0.93 against p = 0.95 in one
call).
| `NoulAnswer` | `noul` (p of yes) |

To branch on the type, use `isinstance` or the `type` field (`"choice"`, `"score"`,
`"noul"`).

## The state

`decide(state, questions)` takes three kinds of state:

| State | Sent as |
|---|---|
| a `ContextWindow` | its messages, read once when `decide` is called (below) |
| a `str` | as-is |
| a `dict` (a JSON object) | as-is |

A window goes through the same layers as for `Model`: static rules, a refreshed state
message, a sliding history. So a System 1 and a System 2 model can decide over the
exact same view. Each message becomes one JSON object:

```json
[
  {"role": "system", "content": "rules"},
  {"role": "assistant", "tool_calls": [{"id": "c1", "name": "look", "arguments": "{\"d\":\"N\"}"}]},
  {"role": "tool", "content": "a wall", "tool_call_id": "c1"}
]
```

Reasoning is left out: it belongs to the model that produced it, and is often
encrypted. Tool calls and their results stay in, since they are part of what
happened. Like `Model`, `decide` never changes the window.

## In a loop

A decision model is stateless: the window is its only memory. When it is the policy
of a loop, write each decision and its outcome into the history yourself, as an agent
loop does with its steps:

```python
for step in range(10):
    state.add(Message(role=Role.USER, content=f"Robot position: {world.position}."))
    decision = await policy.decide(window, questions)
    action = decision.answers["action"].choice
    if action == "STOP":
        break
    history.add(Message(role=Role.ASSISTANT, content=f"Action: {action}"))
    history.add(Message(role=Role.USER, content=world.apply(action)))
```

Without those two `history.add` lines, a robot that has to observe before it moves
observed on every step: it never saw that it already had.
`examples/decision_loop.py` is the whole loop.

A JSON message list and a plain-text transcript of the same window gave the same
answers on two models in a small comparison (8 windows; 2026-12-16), so the window
is sent as structured JSON.

## Decision

```python
class Decision(BaseModel):
    request: DecisionRequest      # what the call sent: state, questions, a copy of the config
    answers: dict[str, Answer]    # one per question, same names
    usage: Usage                  # prompt_tokens, completion_tokens, total_tokens, cost
    model: str | None             # the exact model version that answered
    provider: str | None
    provider_id: str | None       # the generation id

class DecisionRequest(BaseModel):
    state: str | dict | tuple[Message, ...]   # a window is recorded as its messages
    questions: dict[str, Question]
    config: DecisionConfig
```

`Usage` is the same type as for chat calls, so totals over both are
`sum(usages, Usage())`.

## Config

```python
DecisionConfig(model="...", extra_body={"provider": {"data_collection": "deny"}})
```

Generation parameters (temperature, max tokens, tools) don't apply to a decision
model, so `DecisionConfig` has only `model` and `extra_body`, which is merged into
the request body as-is.

## Errors

The same as for chat calls (see [errors](errors.md)): an HTTP error is a
`ProviderError` with the provider's message and status code. A response that is
missing an answer, or has one protonous can't read, is a `ProviderError` too.

Some free decision models only have endpoints that train on prompts; with
`data_collection: "deny"` they fail with HTTP 404 ("No endpoints found matching your
data policy").
