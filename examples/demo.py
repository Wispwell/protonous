"""protonous end to end: tools, layers, a model, a hand-written loop, a trace.

The agent gets a small arithmetic task and a notepad. A state layer at the end of
the window shows it the notepad's current contents, refreshed by the loop after
every step. The run is traced into ./protonous.db, then loaded back and summarized.

    cp .env.example .env            # add OPENROUTER_API_KEY
    python examples/demo.py <model>   # e.g. a reasoning model with tool support
"""
from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime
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


async def main(model_id: str) -> None:
    history = protonous.SlidingWindowLayer()
    history.add(protonous.Message(role=protonous.Role.USER, content=TASK))
    # last, so refreshing it never invalidates the cached prefix
    state = protonous.SingleMessageLayer()
    state.add(notepad_state())
    system = protonous.Message(role=protonous.Role.SYSTEM, content=SYSTEM)
    window = protonous.ContextWindow(layers=[protonous.StaticLayer([system]), history, state])

    config = protonous.OpenrouterConfig(model=model_id, max_tokens=2048, reasoning_effort="low")
    model = protonous.Model(protonous.OpenrouterClient(protonous.get_settings()), config)
    session_id = f"demo-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    session = protonous.Session.create(session_id, {"demo": "notepad"})
    tracer = session.tracer(meta={"task": TASK})  # each step records its own request

    # -- the agent loop: ours to write ----------------------------------------------
    stop = "max_steps"
    with tracer.recording():
        for _ in range(10):
            step = await model.step(window, tools)
            tracer.step(step)
            history.extend(step.messages)  # the step goes into history
            state.add(notepad_state())  # and the notepad view is refreshed
            if not step.tool_results:  # answered without tools: done
                stop = "done"
                break
        tracer.end(stop)
    session.close()

    # -- read the run back ------------------------------------------------------
    trace = protonous.load_session(session.id).runs[tracer.id]
    usage = trace.usage
    print(f"{len(trace.steps)} step(s) · {usage.total_tokens} tokens · ${usage.cost or 0:.4f}")
    print(f"answer: {trace.steps[-1].assistant.content}")
    print(f"replay it with: protonous replay {session.id}")
    print(f"\nnotepad: {notepad}")
    print(f"stop reason: {stop}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python examples/demo.py <openrouter-model-id>")
    asyncio.run(main(sys.argv[1]))
