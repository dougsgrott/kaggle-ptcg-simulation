"""Minimal reference agents for exercising the local engine harness.

These are deliberately not competitive -- the heuristic baseline is issue #05.
`first_n_agent` encodes a fact from the community post-mortems (see
docs/ROADMAP.md): the engine's native option ordering is a strong prior, and
always picking option 0 ("B1") beats an agent that picks uniformly at random
roughly 88-90% of the time. It is used here as a smoke test for the harness --
if a batch of first_n_agent vs random_agent games doesn't land in that range,
something in the engine wiring is broken.
"""

import random


def first_n_agent(obs: dict) -> list[int]:
    return list(range(obs["select"]["maxCount"]))


def random_agent(obs: dict) -> list[int]:
    option_count = len(obs["select"]["option"])
    return random.sample(range(option_count), obs["select"]["maxCount"])
