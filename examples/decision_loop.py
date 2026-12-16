"""A System 1 decision model as the policy of a hand-written loop.

A robot stands on a line. The goal is 3 steps away, on the left or the right, and the
robot only learns which side by observing. Each step the decision model picks one
action over the window; the world applies it, and the loop writes the action and its
outcome into the history, as any agent loop does. That history is the decision
model's only memory: it is stateless, so without it the robot would observe forever.

    cp .env.example .env                              # add OPENROUTER_API_KEY
    python examples/decision_loop.py <decision-model>   # e.g. liquid/d1.3
"""
from __future__ import annotations

import asyncio
import random
import sys

import protonous

RULES = (
    "You control a robot on a line. The goal is 3 steps away, on the left or the "
    "right; the robot doesn't know which until it observes. Reach the goal, then STOP. "
    "Don't waste actions."
)
QUESTIONS: dict[str, protonous.Question] = {
    "action": protonous.Choice(
        instructions="The robot's next action.",
        criteria={
            "OBSERVE": "look around to learn which side the goal is on",
            "LEFT": "move one step left",
            "RIGHT": "move one step right",
            "STOP": "stop: the robot is on the goal",
        },
    )
}


# -- the world --------------------------------------------------------------------


class Line:
    def __init__(self, side: str) -> None:
        self.side = side
        self.goal = -3 if side == "left" else 3
        self.position = 0

    def apply(self, action: str) -> str:
        """Carry out a move and describe what happened."""
        if action == "OBSERVE":
            return f"The goal is on the {self.side}."
        self.position += -1 if action == "LEFT" else 1
        arrived = " The robot is on the goal." if self.position == self.goal else ""
        return f"Moved {action.lower()} to {self.position}.{arrived}"


async def main(model_id: str) -> None:
    world = Line(random.choice(["left", "right"]))

    rules = protonous.StaticLayer([protonous.Message(role=protonous.Role.SYSTEM, content=RULES)])
    history = protonous.SlidingWindowLayer(max_messages=20)
    state = protonous.SingleMessageLayer()  # last: where the robot is now
    window = protonous.ContextWindow(layers=[rules, history, state])

    policy = protonous.DecisionModel(
        protonous.OpenrouterClient(protonous.get_settings()),
        protonous.DecisionConfig(model=model_id),
    )

    # -- the loop: ours to write ------------------------------------------------------
    decisions: list[protonous.Decision] = []  # each one carries the request it sent
    for step in range(10):
        state.add(
            protonous.Message(
                role=protonous.Role.USER,
                content=f"Step {step}. Robot position: {world.position}.",
            )
        )
        decision = await policy.decide(window, QUESTIONS)
        decisions.append(decision)
        answer = decision.answers["action"]
        assert isinstance(answer, protonous.ChoiceAnswer)
        probabilities = {option: round(p, 2) for option, p in answer.probabilities.items()}
        print(f"{step}: {answer.choice:<8} confidence {answer.confidence:.2f}  {probabilities}")
        if answer.choice == "STOP":
            break
        outcome = world.apply(answer.choice)
        # the decision and its outcome go into history, like a chat loop's steps
        history.add(protonous.Message(role=protonous.Role.ASSISTANT, content=f"Action: {answer.choice}"))
        history.add(protonous.Message(role=protonous.Role.USER, content=outcome))

    # -- summarize --------------------------------------------------------------------
    usage = sum((d.usage for d in decisions), protonous.Usage())
    reached = world.position == world.goal
    print(f"\ngoal on the {world.side} · reached: {reached} · {len(decisions)} decision(s)")
    print(f"{usage.total_tokens} tokens · ${usage.cost or 0:.6f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python examples/decision_loop.py <decision-model-id>")
    asyncio.run(main(sys.argv[1]))
