"""Submission entrypoint for the Lucario baseline (issue #05).

Bundled as the `agent/` package alongside `cg/` in the submission tarball
(see src/ptcg_sim/submission/build.py); this main.py is copied to the
tarball's top level and does `from agent.policy import make_agent`.

Kaggle loads main.py via exec() with no __file__ in the namespace (see
docs/engine-notes.md), so deck.csv is resolved cwd-relative with the
/kaggle_simulations/agent/ fallback, matching the #02 submission pattern.
"""

import os

from agent.layers import DEFAULT_LAYERS
from agent.policy import make_agent


def _read_deck() -> list[int]:
    file_path = "deck.csv"
    if not os.path.exists(file_path):
        file_path = "/kaggle_simulations/agent/" + file_path
    with open(file_path, "r") as file:
        lines = [line for line in file.read().split("\n") if line.strip() != ""]
    return [int(line) for line in lines[:60]]


_DECK = _read_deck()
# Only the layers that survived incremental SPRT gating -- see
# agent/layers.py's DEFAULT_LAYERS and docs/issues/05-baseline-agent.md.
_policy_agent = make_agent(_DECK, layer_names=DEFAULT_LAYERS)


def _minimal_legal_action(obs_dict: dict) -> list[int]:
    select = obs_dict.get("select")
    if select is None:
        return _DECK
    return list(range(select["minCount"]))


def agent(obs_dict: dict) -> list[int]:
    try:
        return _policy_agent(obs_dict)
    except Exception:
        # Never let one bad turn Error out the whole episode -- same armor
        # pattern as the #02 baseline.
        try:
            return _minimal_legal_action(obs_dict)
        except Exception:
            return []
