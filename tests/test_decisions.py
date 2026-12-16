"""Decision models: questions, the wire mapping, the client call and DecisionModel.

The response fixtures are real `/decisions` responses (2026-12-16), trimmed.
"""
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pytest

from protonous.client import OpenrouterClient
from protonous.context import Message, Role, ToolCall
from protonous.decisions import (
    Choice,
    ChoiceAnswer,
    DecisionConfig,
    DecisionRequest,
    Noul,
    NoulAnswer,
    Score,
    ScoreAnswer,
    check_questions,
)
from protonous.errors import ConfigurationError, ProtonousError, ProviderError
from protonous.layers import ContextWindow, SingleMessageLayer, SlidingWindowLayer, StaticLayer
from protonous.model import DecisionModel
from protonous.normalizers import (
    normalize_decision,
    normalize_decision_request,
    normalize_state,
)
from protonous.settings import Settings

CONFIG = DecisionConfig(model="d")
QUESTIONS = {
    "action": Choice(
        instructions="Pick the next move.",
        criteria={"LEFT": "turn left", "RIGHT": "turn right", "FORWARD": "go forward"},
    ),
    "risk": Score(instructions="How risky is going forward?", levels=("low", "mid", "high")),
    "blocked": Noul(instructions="Is the path ahead blocked?"),
}
RESPONSE = {
    "model": "nvidia/nemotron-3.5-decision-8b-20261208",
    "answers": {
        "action": {
            "type": "choice",
            "choice": "LEFT",
            "probabilities": {"LEFT": 0.9938, "RIGHT": 0.0043, "FORWARD": 0.0019},
            "confidence": 0.9938,
        },
        "risk": {
            "type": "score",
            "score": 1.9298,
            "legend": {"0": "low", "1": "mid", "2": "high"},
            "probabilities": {"0": 0.0224, "1": 0.0254, "2": 0.9522},
            "confidence": 0.9522,
        },
        "blocked": {"type": "noul", "noul": 0.9979},
    },
    "usage": {"input_tokens": 335, "output_tokens": 1, "cost": 0, "is_byok": False},
    "id": "gen-dec-1",
    "provider": "Nvidia",
}


def _request(state="s", questions=QUESTIONS, config=CONFIG):
    return DecisionRequest(state=state, questions=questions, config=config)


# --- check_questions ---


def test_valid_questions_pass():
    check_questions(QUESTIONS)


@pytest.mark.parametrize(
    "questions",
    [
        {},
        {"": Noul(instructions="?")},
        {"c": Choice(instructions="?", criteria={"only": "one"})},
        {"c": Choice(instructions="?", criteria={str(i): "" for i in range(256)})},
        {"s": Score(instructions="?", levels=("one",))},
        {"s": Score(instructions="?", levels=tuple(str(i) for i in range(11)))},
        {"s": Score(instructions="?", levels=("a", "a"))},
    ],
)
def test_bad_questions_raise(questions):
    with pytest.raises(ConfigurationError):
        check_questions(questions)


def test_limits_are_inclusive():
    check_questions({"c": Choice(instructions="?", criteria={str(i): "" for i in range(255)})})
    check_questions({"s": Score(instructions="?", levels=tuple(str(i) for i in range(10)))})


# --- the request body ---


def test_request_body_maps_each_question_type():
    body = normalize_decision_request(_request())
    assert body == {
        "model": "d",
        "state": "s",
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "Pick the next move.",
                "criteria": {"LEFT": "turn left", "RIGHT": "turn right", "FORWARD": "go forward"},
            },
            "risk": {
                "type": "score",
                "instructions": "How risky is going forward?",
                "criteria": ["low", "mid", "high"],
            },
            "blocked": {"type": "noul", "instructions": "Is the path ahead blocked?"},
        },
    }


def test_json_state_is_sent_as_is_and_extra_body_merges():
    config = DecisionConfig(model="d", extra_body={"provider": {"data_collection": "deny"}})
    body = normalize_decision_request(_request(state={"wall_m": 1}, config=config))
    assert body["state"] == {"wall_m": 1}
    assert body["provider"] == {"data_collection": "deny"}


def test_state_from_messages_keeps_tool_traffic_and_drops_reasoning():
    messages = (
        Message(role=Role.SYSTEM, content="rules"),
        Message(role=Role.USER, content="go"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            reasoning="private thoughts",
            tool_calls=(ToolCall(id="c1", function_name="look", function_arguments='{"d":"N"}'),),
        ),
        Message(role=Role.TOOL, content="a wall", tool_call_id="c1"),
        Message(role=Role.ASSISTANT, content="I see a wall.", reasoning="more thoughts"),
    )
    assert normalize_state(messages) == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "name": "look", "arguments": '{"d":"N"}'}]},
        {"role": "tool", "content": "a wall", "tool_call_id": "c1"},
        {"role": "assistant", "content": "I see a wall."},
    ]
    assert normalize_decision_request(_request(state=messages))["state"] == normalize_state(
        messages
    )


# --- the response ---


def test_response_parses_every_answer_type():
    decision = normalize_decision(RESPONSE, _request())
    action, risk, blocked = (decision.answers[n] for n in ("action", "risk", "blocked"))
    assert action == ChoiceAnswer(
        choice="LEFT",
        probabilities={"LEFT": 0.9938, "RIGHT": 0.0043, "FORWARD": 0.0019},
        confidence=0.9938,
    )
    assert isinstance(risk, ScoreAnswer)
    assert risk.score == 1.9298 and risk.confidence == 0.9522
    assert risk.probabilities == {"low": 0.0224, "mid": 0.0254, "high": 0.9522}
    assert blocked == NoulAnswer(noul=0.9979)
    assert decision.model == "nvidia/nemotron-3.5-decision-8b-20261208"
    assert decision.provider == "Nvidia" and decision.provider_id == "gen-dec-1"
    assert decision.usage.model_dump(exclude_none=True) == {
        "prompt_tokens": 335, "completion_tokens": 1, "total_tokens": 336, "cost": 0,
    }
    assert decision.request == _request()


def test_score_without_legend_names_levels_from_the_question():
    raw = {"answers": {"risk": dict(RESPONSE["answers"]["risk"])}}
    del raw["answers"]["risk"]["legend"]
    questions = {"risk": QUESTIONS["risk"]}
    risk = normalize_decision(raw, _request(questions=questions)).answers["risk"]
    assert set(risk.probabilities) == {"low", "mid", "high"}


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"answers": {"action": RESPONSE["answers"]["action"]}},  # risk, blocked missing
        {"answers": {**RESPONSE["answers"], "blocked": {"type": "mystery"}}},
        {"answers": {**RESPONSE["answers"], "blocked": {"type": "noul"}}},  # no value
        {"answers": {**RESPONSE["answers"], "blocked": {"type": "noul", "noul": None}}},
        {"answers": {**RESPONSE["answers"], "action": {**RESPONSE["answers"]["action"],
                                                       "confidence": None}}},
        {**RESPONSE, "usage": {"input_tokens": 335.5, "output_tokens": 1}},
        {**RESPONSE, "model": 42},
        {"answers": {**RESPONSE["answers"], "action": {"type": "noul", "noul": 0.6}}},  # wrong type
        {"answers": {**RESPONSE["answers"], "action": {**RESPONSE["answers"]["action"],
                                                       "choice": "UP"}}},  # not an option
    ],
)
def test_bad_responses_raise_provider_error(raw):
    with pytest.raises(ProviderError):
        normalize_decision(raw, _request())


# --- the client call ---


def _client(response=RESPONSE, *, raise_on_post=None, seen=None):
    client = OpenrouterClient(Settings(openrouter_api_key="test"))

    async def _post(path, *, body, cast_to):
        if seen is not None:
            seen.update(path=path, body=body, cast_to=cast_to)
        if raise_on_post is not None:
            raise raise_on_post
        return response

    client._client = SimpleNamespace(post=_post)
    return client


async def test_client_posts_to_decisions():
    seen = {}
    decision = await _client(seen=seen).decide(_request())
    assert seen["path"] == "/decisions" and seen["cast_to"] is object
    assert seen["body"] == normalize_decision_request(_request())
    assert decision.answers["action"].choice == "LEFT"


async def test_client_maps_http_errors_without_account_ids():
    response = httpx.Response(400, request=httpx.Request("POST", "https://x/decisions"))
    error = openai.BadRequestError(
        "Error code: 400 - {'user_id': 'user_secret'}",
        response=response,
        body={"message": "Model nope does not exist", "code": 400},
    )
    with pytest.raises(ProviderError) as info:
        await _client(raise_on_post=error).decide(_request())
    assert info.value.status_code == 400
    assert "does not exist" in str(info.value) and "user_secret" not in str(info.value)
    assert isinstance(info.value, ProtonousError)


# --- DecisionModel ---


class RecordingClient:
    def __init__(self):
        self.requests = []

    async def decide(self, request):
        self.requests.append(request)
        return normalize_decision(RESPONSE, request)


async def test_decide_reads_the_window_once_and_leaves_it_alone():
    state = SingleMessageLayer()
    state.add(Message(role=Role.USER, content="wall ahead"))
    history = SlidingWindowLayer()
    window = ContextWindow(
        layers=[StaticLayer([Message(role=Role.SYSTEM, content="rules")]), state, history]
    )
    client = RecordingClient()
    decision = await DecisionModel(client, CONFIG).decide(window, QUESTIONS)
    assert [m.content for m in decision.request.state] == ["rules", "wall ahead"]
    assert len(window.view()) == 2  # nothing was added
    history.add(Message(role=Role.USER, content="later"))
    assert len(decision.request.state) == 2  # the request is a snapshot


async def test_decide_accepts_strings_and_json_and_copies_the_config():
    client = RecordingClient()
    dm = DecisionModel(client, DecisionConfig(model="d", extra_body={"a": 1}))
    await dm.decide("text", QUESTIONS)
    await dm.decide({"wall_m": 1}, QUESTIONS)
    dm.config.extra_body["a"] = 2
    assert [r.state for r in client.requests] == ["text", {"wall_m": 1}]
    assert client.requests[0].config.extra_body == {"a": 1}


async def test_the_request_record_is_a_deep_copy():
    client = RecordingClient()
    dm = DecisionModel(client, CONFIG)
    state = {"robot": {"x": 0}}
    criteria = {"LEFT": "l", "RIGHT": "r"}
    questions = {"action": Choice(instructions="?", criteria=criteria)}
    decision = await dm.decide(state, questions)
    state["robot"]["x"] = 5
    criteria["UP"] = "u"
    questions["action"].criteria["DOWN"] = "d"
    assert decision.request.state == {"robot": {"x": 0}}
    assert decision.request.questions["action"].criteria == {"LEFT": "l", "RIGHT": "r"}


async def test_decide_checks_questions_before_calling():
    client = RecordingClient()
    with pytest.raises(ConfigurationError):
        await DecisionModel(client, CONFIG).decide("s", {})
    assert client.requests == []
