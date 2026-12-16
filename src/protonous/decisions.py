"""System 1 decision models: typed questions in, a probability per option out.

A decision model doesn't generate text. It reads a state once and answers every
question in one pass:

- `Choice`: pick one of 2–255 named options.
- `Score`:  place the state on 2–10 ordered levels.
- `Noul`:   yes or no.

These are the data types; `DecisionModel` (in `model.py`) makes the call, and
`normalizers.py` maps them to the wire format.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .context import Message, Usage
from .errors import ConfigurationError

MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10


class DecisionConfig(BaseModel):
    """Per-request parameters for a decision model. `extra_body` goes into the
    request body as-is (e.g. `{"provider": {...}}`)."""

    model: str
    extra_body: dict[str, Any] | None = None


class Choice(BaseModel):
    """Pick one option. `criteria` maps each option to what it means."""

    model_config = ConfigDict(frozen=True)

    instructions: str
    criteria: dict[str, str]
    type: Literal["choice"] = "choice"


class Score(BaseModel):
    """Place the state on ordered levels, lowest first."""

    model_config = ConfigDict(frozen=True)

    instructions: str
    levels: tuple[str, ...]
    type: Literal["score"] = "score"


class Noul(BaseModel):
    """A yes/no question."""

    model_config = ConfigDict(frozen=True)

    instructions: str
    type: Literal["noul"] = "noul"


Question = Choice | Score | Noul


class ChoiceAnswer(BaseModel):
    """The picked option and a probability per option. `confidence` is the provider's
    own confidence in the pick: close to, but not always equal to, the pick's
    probability."""

    model_config = ConfigDict(frozen=True)

    choice: str
    probabilities: dict[str, float]
    confidence: float
    type: Literal["choice"] = "choice"


class ScoreAnswer(BaseModel):
    """`score` is the expected level as a 0-based index into the levels (a float: 1.9
    is close to the third level). `probabilities` is keyed by level name;
    `confidence` is the provider's own confidence, as for ChoiceAnswer."""

    model_config = ConfigDict(frozen=True)

    score: float
    probabilities: dict[str, float]
    confidence: float
    type: Literal["score"] = "score"


class NoulAnswer(BaseModel):
    """`noul` is the probability of yes."""

    model_config = ConfigDict(frozen=True)

    noul: float
    type: Literal["noul"] = "noul"


Answer = ChoiceAnswer | ScoreAnswer | NoulAnswer


class DecisionRequest(BaseModel):
    """What one decision call sent. `state` is a string, a JSON object, or the
    messages of a window as read when the call was made."""

    model_config = ConfigDict(frozen=True)

    state: str | dict[str, Any] | tuple[Message, ...]
    questions: dict[str, Question]
    config: DecisionConfig


class Decision(BaseModel):
    """One decision call: the request, an answer per question (same names), and what
    the provider reported about the call. `model` is the exact model version that
    answered."""

    model_config = ConfigDict(frozen=True)

    request: DecisionRequest
    answers: dict[str, Answer]
    usage: Usage = Usage()
    model: str | None = None
    provider: str | None = None
    provider_id: str | None = None


def check_questions(questions: Mapping[str, Question]) -> None:
    """Raise ConfigurationError for questions the provider would reject or that make
    no sense: none at all, an empty name, too few or too many options or levels."""
    if not questions:
        raise ConfigurationError("a decision needs at least one question")
    for name, question in questions.items():
        if not name:
            raise ConfigurationError("question names must not be empty")
        if isinstance(question, Choice):
            if not 2 <= len(question.criteria) <= MAX_CHOICE_OPTIONS:
                raise ConfigurationError(
                    f"choice {name!r} needs 2–{MAX_CHOICE_OPTIONS} options,"
                    f" got {len(question.criteria)}"
                )
        elif isinstance(question, Score):
            if not 2 <= len(question.levels) <= MAX_SCORE_LEVELS:
                raise ConfigurationError(
                    f"score {name!r} needs 2–{MAX_SCORE_LEVELS} levels,"
                    f" got {len(question.levels)}"
                )
            if len(set(question.levels)) != len(question.levels):
                raise ConfigurationError(f"score {name!r} has duplicate levels")
