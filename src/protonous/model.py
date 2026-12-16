"""A model to call, and the calls an agent is built from.

    model = Model(OpenrouterClient(get_settings()), OpenrouterConfig(model="..."))
    reply = await model.call(window, tools)    # one streamed call -> Message
    step = await model.step(window, tools)     # the call plus its tool calls -> Step
    step.request                               # what the call sent: messages, config, tools

    async with model.stream(window, tools) as stream:   # the same call, chunk by chunk
        async for chunk in stream:
            ...
        step = await stream.step()

None of them touches the window: what goes into it, when, and what gets evicted is
the caller's loop. The window is read once, when the stream is created; that view is
what gets sent, and what the Request records. The only check is on the request
itself: tool calls in it must be paired with their results (ToolPairingError
otherwise).

A System 1 decision model answers typed questions about the same window, in one
non-generating pass:

    dm = DecisionModel(OpenrouterClient(get_settings()), DecisionConfig(model="..."))
    decision = await dm.decide(window, {"move": Choice(...), "safe": Noul(...)})
    decision.answers["move"].probabilities
"""
from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict

from .client import OpenrouterClient, OpenrouterConfig
from .context import Message, MessageChunk, ToolSpec, Usage, check_pairing
from .decisions import Decision, DecisionConfig, DecisionRequest, Question, check_questions
from .errors import StreamIncompleteError
from .layers import ContextWindow
from .tools import Tool, run_tools


class Request(BaseModel):
    """What one model call sent: the window's messages as read when the stream was
    created, a copy of the config, and the specs of the tools offered."""

    model_config = ConfigDict(frozen=True)

    messages: tuple[Message, ...]
    config: OpenrouterConfig
    tools: tuple[ToolSpec, ...] = ()


class Step(BaseModel):
    """One turn: the request, the model's reply, and the results of its tool calls,
    in call order. `tool_results` is empty when the model answered without calling
    tools."""

    model_config = ConfigDict(frozen=True)

    request: Request
    assistant: Message
    tool_results: tuple[Message, ...] = ()

    @property
    def messages(self) -> tuple[Message, ...]:
        """The reply followed by its tool results: what to add to a history."""
        return (self.assistant, *self.tool_results)

    @property
    def usage(self) -> Usage:
        """What this step's model call consumed (empty if the provider reported none)."""
        return self.assistant.usage or Usage()


class Model:
    """What to call (the client) and how (the per-request config)."""

    def __init__(self, client: OpenrouterClient, config: OpenrouterConfig) -> None:
        self.client = client
        self.config = config

    def stream(self, window: ContextWindow, tools: Sequence[Tool] = ()) -> ReplyStream:
        """One model call over `window`, offering `tools`, as a stream of chunks.
        The request is checked now and sent when the stream is first read."""
        return ReplyStream(self, window, tools)

    async def call(self, window: ContextWindow, tools: Sequence[Tool] = ()) -> Message:
        """One model call; returns the assembled reply."""
        return await self.stream(window, tools).collect()

    async def step(self, window: ContextWindow, tools: Sequence[Tool] = ()) -> Step:
        """One turn: `call`, then run the reply's tool calls in order."""
        return await self.stream(window, tools).step()


class ReplyStream:
    """One model call, read chunk by chunk.

    `request` is what the call sends, fixed when the stream is created. Iterate it
    for the chunks as they arrive (content, reasoning and tool-call
    fragments); then `reply` is the assembled Message and `await step()` runs its
    tool calls. `collect()` and `step()` read whatever hasn't been read yet, so they
    work without iterating at all.

    A stream that is closed early (`async with` exits, `aclose()`) or fails has no
    reply: `reply`, `collect()` and `step()` raise StreamIncompleteError. Use
    `async with` whenever the loop might stop reading early, so the connection is
    closed right away.
    """

    def __init__(self, model: Model, window: ContextWindow, tools: Sequence[Tool]) -> None:
        self.request = Request(
            messages=tuple(window.view()),
            config=model.config.model_copy(deep=True),  # later config edits don't reach it
            tools=tuple(tool.spec for tool in tools),
        )
        check_pairing(self.request.messages)
        self._tools = tools
        self._chunks = model.client.stream(
            self.request.messages, self.request.config, self.request.tools or None
        )
        self._acc = MessageChunk()
        self._state: Literal["open", "done", "failed", "closed"] = "open"
        self._reply: Message | None = None

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> MessageChunk:
        if self._state != "open":
            raise StopAsyncIteration
        try:
            chunk = await anext(self._chunks)
        except StopAsyncIteration:
            self._state = "done"
            self._reply = self._acc.convert()
            raise
        except BaseException:
            self._state = "failed"
            raise
        self._acc = self._acc + chunk
        return chunk

    @property
    def reply(self) -> Message:
        """The assembled reply; only once the stream has been read to the end."""
        if self._reply is None:
            raise StreamIncompleteError(f"the stream is {self._state}, so it has no reply")
        return self._reply

    async def collect(self) -> Message:
        """Read the rest of the stream (if any) and return the reply."""
        async for _ in self:
            pass
        return self.reply

    async def step(self) -> Step:
        """Read the rest of the stream, then run the reply's tool calls in order."""
        reply = await self.collect()
        return Step(
            request=self.request,
            assistant=reply,
            tool_results=await run_tools(self._tools, reply),
        )

    async def aclose(self) -> None:
        """Stop reading and close the connection. Without a finished stream there is
        no reply afterwards."""
        if self._state == "open":
            self._state = "closed"
        await self._chunks.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class DecisionModel:
    """A System 1 decision model to call (the client) and how (the config)."""

    def __init__(self, client: OpenrouterClient, config: DecisionConfig) -> None:
        self.client = client
        self.config = config

    async def decide(
        self,
        state: ContextWindow | str | Mapping[str, Any],
        questions: Mapping[str, Question],
    ) -> Decision:
        """Answer every question about `state` in one call. A window is read once,
        now, and sent as its messages (see normalizers.normalize_state); a string or
        a JSON object is sent as-is. Like `Model`, it never touches the window."""
        check_questions(questions)
        request = DecisionRequest(
            state=_state(state),
            # deep copies: later edits to the state or questions don't reach the record
            questions={name: q.model_copy(deep=True) for name, q in questions.items()},
            config=self.config.model_copy(deep=True),  # later config edits don't reach it
        )
        return await self.client.decide(request)


def _state(
    state: ContextWindow | str | Mapping[str, Any],
) -> str | dict[str, Any] | tuple[Message, ...]:
    if isinstance(state, ContextWindow):
        return tuple(state.view())
    return state if isinstance(state, str) else copy.deepcopy(dict(state))
