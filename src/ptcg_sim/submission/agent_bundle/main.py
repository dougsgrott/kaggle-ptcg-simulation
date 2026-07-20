"""First-index ("B1") baseline agent.

Self-contained on purpose: this file is bundled verbatim as the top-level
main.py of the submission tarball, so it must not import anything besides the
standard library and the `cg` package that ships alongside it in the same
bundle (see src/ptcg_sim/submission/build.py). It cannot import `ptcg_sim`.

Kaggle loads this file with exec() and no __file__ in the namespace (see
docs/engine-notes.md), so all paths below are cwd-relative with a
/kaggle_simulations/agent/ fallback, matching the official sample main.py.

Strategy: always pick the engine's first-enumerated option(s). Per the
community post-mortems in docs/ROADMAP.md, the engine's native option
ordering is a strong prior on its own -- this beat a random-move agent ~80%
of the time locally (see docs/engine-notes.md). It is deliberately simple:
the goal of this submission is to validate the pipeline end-to-end (#02), not
to be competitive (that's #05).
"""

import os


def _read_deck() -> list[int]:
    file_path = "deck.csv"
    if not os.path.exists(file_path):
        file_path = "/kaggle_simulations/agent/" + file_path
    with open(file_path, "r") as file:
        lines = [line for line in file.read().split("\n") if line.strip() != ""]
    return [int(line) for line in lines[:60]]


_DECK = _read_deck()


def _first_option_action(obs_dict: dict) -> list[int]:
    select = obs_dict.get("select")
    if select is None:
        return _DECK
    return list(range(select["maxCount"]))


def _minimal_legal_action(obs_dict: dict) -> list[int]:
    """Last-resort fallback if even the primary strategy raises."""
    select = obs_dict.get("select")
    if select is None:
        return _DECK
    return list(range(select["minCount"]))


def agent(obs_dict: dict) -> list[int]:
    try:
        return _first_option_action(obs_dict)
    except Exception:
        # Never let one bad turn Error out the whole episode.
        try:
            return _minimal_legal_action(obs_dict)
        except Exception:
            return []
