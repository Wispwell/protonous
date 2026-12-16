"""protonous end to end: tools, layers, a model, a hand-written loop.

The agent gets a small arithmetic task and a notepad. A state layer at the end of
the window shows it the notepad's current contents, refreshed by the loop after
every step. The steps are kept in a list and summarized at the end. Given a decision
model too, a System 1 model then judges the same window in one non-generating call.

    cp .env.example .env            # add OPENROUTER_API_KEY
    python examples/demo.py <model>   # e.g. a reasoning model with tool support
    python examples/demo.py <model> <decision-model>   # e.g. liquid/d1.3
"""
from __future__ import annotations

import asyncio
import sys
from typing import Annotated

from pydantic import Field

import protonous

SYSTEM = (
    "You are a careful assistant. Use the tools for every calculation, and record "
    "results in the notepad before giving your final answer."
)
TASK = "Compute (17 + 25) * 3. Write the result to the notepad, then state it."


# -- tools ------------------------------------------------------------------------

notepad: list[str] = []
tools = protonous.Toolbox()


@tools.tool
async def add(a: float, b: float) -> str:
    """Add two numbers."""
    return str(a + b)


@tools.tool
async def multiply(a: float, b: float) -> str:
    """Multiply two numbers."""
    return str(a * b)


@tools.tool
async def write_note(text: Annotated[str, Field(description="What to write down.")]) -> str:
    """Write a line to the notepad."""
    notepad.append(text)
    return f"noted ({len(notepad)} note(s) total)"


# -- context ----------------------------------------------------------------------

def notepad_state() -> protonous.Message:
    lines = "\n".join(f"- {line}" for line in notepad) or "(empty)"
    return protonous.Message(role=protonous.Role.SYSTEM, content=f"Notepad contents:\n{lines}")


async def main(model_id: str, decision_model_id: str | None = None) -> None:
    history = protonous.SlidingWindowLayer()
    history.add(protonous.Message(role=protonous.Role.USER, content=TASK))
    # last, so refreshing it never invalidates the cached prefix
    state = protonous.SingleMessageLayer()
    state.add(notepad_state())
    system = protonous.Message(role=protonous.Role.SYSTEM, content=SYSTEM)
    window = protonous.ContextWindow(layers=[protonous.StaticLayer([system]), history, state])

    config = protonous.OpenrouterConfig(model=model_id, max_tokens=2048, reasoning_effort="low")
    client = protonous.OpenrouterClient(protonous.get_settings())
    model = protonous.Model(client, config)

    # -- the agent loop: ours to write ----------------------------------------------
    steps: list[protonous.Step] = []  # each step carries the request it sent
    stop = "max_steps"
    for _ in range(10):
        step = await model.step(window, tools)
        steps.append(step)
        history.extend(step.messages)  # the step goes into history
        state.add(notepad_state())  # and the notepad view is refreshed
        if not step.tool_results:  # answered without tools: done
            stop = "done"
            break

    # -- summarize ------------------------------------------------------------------
    usage = sum((s.usage for s in steps), protonous.Usage())
    print(f"{len(steps)} step(s) · {usage.total_tokens} tokens · ${usage.cost or 0:.4f}")
    print(f"answer: {steps[-1].assistant.content}")
    print(f"\nnotepad: {notepad}")
    print(f"stop reason: {stop}")

    # -- System 1: a decision model judges the same window ---------------------------
    if decision_model_id is None:
        return
    judge = protonous.DecisionModel(client, protonous.DecisionConfig(model=decision_model_id))
    decision = await judge.decide(
        window,
        {
            "done": protonous.Noul(instructions="Has the assistant fully completed the task?"),
            "grounding": protonous.Score(
                instructions="How well do the tool results support the final answer?",
                levels=("weak", "partial", "strong"),
            ),
        },
    )
    done, grounding = decision.answers["done"], decision.answers["grounding"]
    assert isinstance(done, protonous.NoulAnswer)
    assert isinstance(grounding, protonous.ScoreAnswer)
    print(f"\nSystem 1 ({decision.model}) · ${decision.usage.cost or 0:.6f}")
    print(f"done: p(yes) = {done.noul:.2f}")
    print(f"grounding: {grounding.probabilities}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python examples/demo.py <openrouter-model-id> [<decision-model-id>]")
    asyncio.run(main(*sys.argv[1:]))
