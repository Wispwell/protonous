"""The only code that speaks an OpenAI/OpenRouter shape.

- normalize_in:       our messages -> the SDK `messages` list (pure mapping).
- normalize_tools:    our ToolSpecs -> the SDK `tools` list.
- normalize_chunk:    one streaming SDK delta -> our MessageChunk.
- normalize_decision_request: a DecisionRequest -> the `/decisions` request body.
- normalize_decision: a `/decisions` response -> our Decision.

Reasoning round-trips: every assistant message in the window carries its
`reasoning_details` back out,
in original order and unmodified, as OpenRouter requires to keep reasoning across
tool-calling turns. If a provider returned only a raw `reasoning` string, that goes
back instead. OpenRouter's `reasoning` / `reasoning_details` are provider extensions,
so they're read defensively.
"""
from collections.abc import Sequence
from typing import Any

from .context import (
    Message,
    MessageChunk,
    ReasoningDetail,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)
from .decisions import (
    Answer,
    Choice,
    ChoiceAnswer,
    Decision,
    DecisionRequest,
    NoulAnswer,
    Question,
    Score,
    ScoreAnswer,
)
from .errors import ProviderError


def normalize_in(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Map messages, in order, to SDK messages. Every assistant message carries its
    reasoning back out."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {"role": msg.role.value, "content": msg.content}
        if msg.role is Role.ASSISTANT and msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {"name": tc.function_name, "arguments": tc.function_arguments},
                }
                for tc in msg.tool_calls
            ]
        if msg.role is Role.ASSISTANT:
            if msg.reasoning_details:
                entry["reasoning_details"] = [
                    rd.model_dump(exclude_none=True) for rd in msg.reasoning_details
                ]
            elif msg.reasoning is not None:
                entry["reasoning"] = msg.reasoning
        if msg.role is Role.TOOL and msg.tool_call_id is not None:
            entry["tool_call_id"] = msg.tool_call_id
        out.append(entry)
    return out


def normalize_tools(specs: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    """Our ToolSpecs -> the SDK `tools` list (function tools only)."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in specs
    ]


def _to_tool_calls(raw: Any) -> tuple[ToolCall, ...] | None:
    if not raw:
        return None
    calls: list[ToolCall] = []
    for tc in raw:
        fn = getattr(tc, "function", None)
        calls.append(
            ToolCall(
                id=getattr(tc, "id", None) or "",
                type=getattr(tc, "type", None) or "function",
                index=getattr(tc, "index", None),
                function_name=(getattr(fn, "name", None) or "") if fn is not None else "",
                function_arguments=(getattr(fn, "arguments", None) or "") if fn is not None else "",
            )
        )
    return tuple(calls)


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _to_reasoning_details(raw: Any) -> tuple[ReasoningDetail, ...] | None:
    """Every field of every block, modelled or not: blocks go back unmodified."""
    if not raw:
        return None
    return tuple(ReasoningDetail.model_validate(_fields(rd)) for rd in raw)


def _fields(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        fields = dict(block)
    elif hasattr(block, "model_dump"):
        fields = block.model_dump()
    else:
        fields = dict(vars(block))
    fields["type"] = fields.get("type") or ""
    return {name: value for name, value in fields.items() if value is not None}


def _to_usage(raw: Any) -> Usage | None:
    if raw is None:
        return None
    ctd = getattr(raw, "completion_tokens_details", None)
    ptd = getattr(raw, "prompt_tokens_details", None)
    return Usage(
        prompt_tokens=getattr(raw, "prompt_tokens", None),
        completion_tokens=getattr(raw, "completion_tokens", None),
        total_tokens=getattr(raw, "total_tokens", None),
        reasoning_tokens=getattr(ctd, "reasoning_tokens", None) if ctd is not None else None,
        cached_tokens=getattr(ptd, "cached_tokens", None) if ptd is not None else None,
        cache_write_tokens=(
            getattr(ptd, "cache_write_tokens", None) if ptd is not None else None
        ),
        cost=getattr(raw, "cost", None),  # OpenRouter extension
    )


def normalize_chunk(chunk: Any) -> MessageChunk:
    choices = getattr(chunk, "choices", None) or []
    choice = choices[0] if choices else None
    delta = getattr(choice, "delta", None) if choice is not None else None
    role = _get(delta, "role") if delta is not None else None
    return MessageChunk(
        content=_get(delta, "content") if delta is not None else None,
        role=Role(role) if role else None,
        reasoning=_get(delta, "reasoning") if delta is not None else None,
        reasoning_details=(
            _to_reasoning_details(_get(delta, "reasoning_details")) if delta is not None else None
        ),
        tool_calls=_to_tool_calls(_get(delta, "tool_calls")) if delta is not None else None,
        stop_reason=getattr(choice, "finish_reason", None) if choice is not None else None,
        usage=_to_usage(getattr(chunk, "usage", None)),
        provider_id=getattr(chunk, "id", None),
    )


# --- decision models (`POST /decisions`) ---


def normalize_state(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """A window's messages as a decision state: one JSON object per message with its
    role and content, plus tool calls and the id a tool result answers. Reasoning is
    dropped: it belongs to the model that produced it, and is often encrypted."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {"role": msg.role.value}
        if msg.content is not None:
            entry["content"] = msg.content
        if msg.tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "name": tc.function_name, "arguments": tc.function_arguments}
                for tc in msg.tool_calls
            ]
        if msg.role is Role.TOOL and msg.tool_call_id is not None:
            entry["tool_call_id"] = msg.tool_call_id
        out.append(entry)
    return out


def _question(question: Question) -> dict[str, Any]:
    entry: dict[str, Any] = {"type": question.type, "instructions": question.instructions}
    if isinstance(question, Choice):
        entry["criteria"] = dict(question.criteria)
    elif isinstance(question, Score):
        entry["criteria"] = list(question.levels)
    return entry


def normalize_decision_request(request: DecisionRequest) -> dict[str, Any]:
    """The `/decisions` request body. `extra_body` keys are merged in last."""
    state = request.state
    body: dict[str, Any] = {
        "model": request.config.model,
        "state": normalize_state(state) if isinstance(state, tuple) else state,
        "questions": {name: _question(q) for name, q in request.questions.items()},
    }
    body.update(request.config.extra_body or {})
    return body


def _answer(name: str, raw: Any, question: Question | None) -> Answer:
    kind = _get(raw, "type")
    if question is not None and kind != question.type:
        raise ProviderError(f"answer {name!r} is a {kind!r}, but a {question.type!r} was asked")
    if kind == "choice":
        if isinstance(question, Choice) and raw["choice"] not in question.criteria:
            raise ProviderError(f"answer {name!r} picked {raw['choice']!r}, not one of the options")
        return ChoiceAnswer(
            choice=raw["choice"],
            probabilities=dict(raw.get("probabilities") or {}),
            confidence=raw["confidence"],
        )
    if kind == "score":
        # Probabilities come keyed by level index; the legend names the levels.
        legend = raw.get("legend") or {}
        if not legend and isinstance(question, Score):
            legend = {str(i): level for i, level in enumerate(question.levels)}
        return ScoreAnswer(
            score=raw["score"],
            probabilities={
                legend.get(index, index): p for index, p in (raw.get("probabilities") or {}).items()
            },
            confidence=raw["confidence"],
        )
    if kind == "noul":
        return NoulAnswer(noul=raw["noul"])
    raise ProviderError(f"answer {name!r} has an unknown type: {kind!r}")


def _to_decision_usage(raw: Any) -> Usage:
    if not isinstance(raw, dict):
        return Usage()
    prompt, completion = raw.get("input_tokens"), raw.get("output_tokens")
    total = prompt + completion if prompt is not None and completion is not None else None
    return Usage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=total, cost=raw.get("cost")
    )


def normalize_decision(raw: Any, request: DecisionRequest) -> Decision:
    """A `/decisions` response -> our Decision. A response protonous can't read
    raises ProviderError: no answer for a question asked, an answer of another type
    than asked, a choice that isn't an option, a missing or wrongly typed field."""
    if not isinstance(raw, dict) or not isinstance(raw.get("answers"), dict):
        raise ProviderError("decision response has no answers")
    answers = raw["answers"]
    missing = [name for name in request.questions if name not in answers]
    if missing:
        raise ProviderError(f"decision response is missing answers: {', '.join(missing)}")
    try:
        return Decision(
            request=request,
            answers={
                name: _answer(name, value, request.questions.get(name))
                for name, value in answers.items()
            },
            usage=_to_decision_usage(raw.get("usage")),
            model=raw.get("model"),
            provider=raw.get("provider"),
            provider_id=raw.get("id"),
        )
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        # ValueError covers pydantic's ValidationError (a null or wrongly typed field)
        raise ProviderError(f"malformed decision response: {type(e).__name__}: {e}") from None
