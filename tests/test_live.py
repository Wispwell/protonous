"""Live model smokes — deselected by default.

Run deliberately: `pytest -m model` with OPENROUTER_API_KEY in .env, plus
PROTONOUS_TEST_MODEL (a chat model) and/or PROTONOUS_TEST_DECISION_MODEL (a decision
model); the tests for an unset one are skipped. Costs a fraction of a cent.
"""
import os

import pytest

from protonous.client import OpenrouterClient, OpenrouterConfig, collect
from protonous.context import Message, Role
from protonous.layers import ContextWindow, StaticLayer
from protonous.settings import get_settings

MODEL = os.environ.get("PROTONOUS_TEST_MODEL")

pytestmark = pytest.mark.model
needs_model = pytest.mark.skipif(not MODEL, reason="set PROTONOUS_TEST_MODEL to run live smokes")


def _client() -> OpenrouterClient:
    return OpenrouterClient(get_settings())


def _ctx() -> ContextWindow:
    return ContextWindow(
        layers=[StaticLayer([Message(role=Role.USER, content="Reply with exactly one word: hello")])]
    )


def _config() -> OpenrouterConfig:
    return OpenrouterConfig(
        # generous headroom: if the model reasons, its reasoning tokens count
        # against max_tokens — too small a budget gets consumed before any content.
        model=MODEL,
        max_tokens=1024,
        extra_body={"provider": {"data_collection": "deny"}},
    )


@needs_model
async def test_live_complete():
    msg = await _client().complete(_ctx().view(), _config())
    assert msg.role is Role.ASSISTANT
    assert msg.content and msg.content.strip()
    assert msg.usage is not None
    assert msg.usage.prompt_tokens and msg.usage.completion_tokens and msg.usage.total_tokens
    assert msg.usage.cost is not None  # OpenRouter reports cost in the final chunk
    assert msg.provider_id


@needs_model
async def test_live_stream_collect():
    msg = await collect(_client().stream(_ctx().view(), _config()))
    assert msg.role is Role.ASSISTANT
    assert msg.content and msg.content.strip()


@needs_model
async def test_live_loop_uses_a_tool():
    from protonous.layers import SlidingWindowLayer
    from protonous.model import Model
    from protonous.tools import tool

    @tool
    async def add(a: int, b: int) -> str:
        """Add two integers."""
        return str(a + b)

    history = SlidingWindowLayer()
    history.add(
        Message(role=Role.USER, content="Use the add tool to compute 17 + 25, then state the result.")
    )
    window = ContextWindow(layers=[history])
    model = Model(_client(), _config())
    steps = []
    for _ in range(4):
        step = await model.step(window, [add])
        steps.append(step)
        history.extend(step.messages)
        if not step.tool_results:
            break
    assert not steps[-1].tool_results  # finished by answering
    assert any(step.tool_results for step in steps)
    assert "42" in (steps[-1].assistant.content or "")


@needs_model
async def test_live_stream_chunks_and_early_close():
    from protonous.errors import StreamIncompleteError
    from protonous.model import Model

    model = Model(_client(), _config())
    stream = model.stream(_ctx())
    chunks = [chunk async for chunk in stream]
    assert len(chunks) > 1 and stream.reply.content and stream.reply.usage is not None

    long_ask = ContextWindow(
        layers=[StaticLayer([Message(role=Role.USER, content="Count from 1 to 300, one per line.")])]
    )
    async with model.stream(long_ask) as stream:
        async for _chunk in stream:
            break  # stop right away; the connection is closed on exit
    try:
        _ = stream.reply
        raise AssertionError("an early-closed stream must not have a reply")
    except StreamIncompleteError:
        pass


DECISION_MODEL = os.environ.get("PROTONOUS_TEST_DECISION_MODEL")


@pytest.mark.skipif(
    not DECISION_MODEL, reason="set PROTONOUS_TEST_DECISION_MODEL to run the decision smoke"
)
async def test_live_decision_over_a_window():
    from protonous.decisions import (
        Choice,
        ChoiceAnswer,
        DecisionConfig,
        Noul,
        NoulAnswer,
        Score,
        ScoreAnswer,
    )
    from protonous.model import DecisionModel

    window = ContextWindow(
        layers=[
            StaticLayer([Message(role=Role.SYSTEM, content="You steer a robot in a corridor.")]),
            StaticLayer([Message(role=Role.USER, content="A wall is 1 m ahead; a door is on the left.")]),
        ]
    )
    dm = DecisionModel(
        _client(),
        DecisionConfig(model=DECISION_MODEL, extra_body={"provider": {"data_collection": "deny"}}),
    )
    decision = await dm.decide(
        window,
        {
            "move": Choice(
                instructions="The next move.",
                criteria={"LEFT": "through the door", "FORWARD": "straight ahead"},
            ),
            "risk": Score(instructions="Risk of going forward.", levels=("low", "mid", "high")),
            "blocked": Noul(instructions="Is the way straight ahead blocked?"),
        },
    )
    move, risk, blocked = (decision.answers[n] for n in ("move", "risk", "blocked"))
    assert isinstance(move, ChoiceAnswer) and move.choice in ("LEFT", "FORWARD")
    assert abs(sum(move.probabilities.values()) - 1) < 1e-3
    assert isinstance(risk, ScoreAnswer) and set(risk.probabilities) == {"low", "mid", "high"}
    assert 0 <= risk.score <= 2
    assert isinstance(blocked, NoulAnswer) and 0 <= blocked.noul <= 1
    assert decision.usage.prompt_tokens and decision.model and decision.provider_id
