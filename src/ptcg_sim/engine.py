"""Thin wrapper around the vendored `cg` engine SDK for playing single local games.

The engine (`libcg.so`/`.dll`/`.dylib`, loaded via ctypes in `cg.sim`) tracks exactly
one in-progress battle per process: `cg.sim.Battle` is a class with class-level
(not instance-level) state. Running games concurrently requires separate
processes, not threads -- see `ptcg_sim.runner` for the parallel driver.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import paths

paths.ensure_cg_importable()

from cg.game import battle_finish, battle_select, battle_start, visualize_data  # noqa: E402

Agent = Callable[[dict], list[int]]


def load_deck(path: Path | str) -> list[int]:
    text = Path(path).read_text()
    lines = [line for line in text.split("\n") if line.strip() != ""]
    deck = [int(line) for line in lines[:60]]
    if len(deck) != 60:
        raise ValueError(f"{path}: expected 60 card ids, got {len(deck)}")
    return deck


@dataclass
class GameResult:
    winner: int | None  # 0 or 1 = that player index won, 2 = draw, None = battle never started (bad deck) or truncated
    turns: int
    error_player: int | None = None
    error_type: int | None = None
    battle_log: list[dict] = field(default_factory=list)  # visualizer-format JSON, only if collect_log=True
    truncated: bool = False  # hit max_turns without the engine reporting a result -- see play_one_game


# Some deck/agent combinations can produce a genuine infinite (or extremely
# long) decision loop rather than a crash -- e.g. a repeatable energy-shuffle
# effect paired with a deterministic "always pick the first option" pilot.
# Found while bench-testing issue #04's deck database: a legal deck (passes
# battle_start) locked into a 3-step MAIN/ATTACH/SWITCH_ENERGY cycle against
# first_n_agent for 2,000+ turns with no result. Default generously above any
# normal game's turn count (docs/engine-notes.md: ~40 turns/game average) so
# this only fires on genuine degenerate loops.
DEFAULT_MAX_TURNS = 1000


def play_one_game(
    agent_a: Agent,
    agent_b: Agent,
    deck_a: list[int],
    deck_b: list[int],
    collect_log: bool = False,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> GameResult:
    """Play a single local game to completion and return the result.

    agent_a/agent_b are called as agent(obs_dict) -> list[int], where obs_dict is
    the raw dict the engine returns (matching what Kaggle's `cabt` env forwards to
    submitted agents). Deck selection is not routed through the agents here --
    decks are handed directly to `battle_start`.

    If the game exceeds max_turns without the engine reporting a result, the
    battle is abandoned and returned as truncated (winner=None) rather than
    looping forever -- see DEFAULT_MAX_TURNS.
    """
    obs, start_data = battle_start(deck_a, deck_b)
    if obs is None:
        return GameResult(
            winner=None,
            turns=0,
            error_player=start_data.errorPlayer,
            error_type=start_data.errorType,
        )

    agents = [agent_a, agent_b]
    obs_log = [None]
    action_log = [None]
    turns = 0
    truncated = False
    try:
        while obs["current"]["result"] < 0:
            if turns >= max_turns:
                truncated = True
                break
            player = obs["current"]["yourIndex"]
            action = agents[player](obs)
            if collect_log:
                logged_obs = dict(obs)
                logged_obs.pop("search_begin_input", None)
                obs_log.append(logged_obs)
                action_log.append(action)
            obs = battle_select(action)
            turns += 1

        battle_log: list[dict] = []
        if truncated:
            winner = None
        else:
            winner = obs["current"]["result"]
            if collect_log:
                battle_log = json.loads(visualize_data())
                for i in range(len(battle_log)):
                    battle_log[i]["obs"] = obs_log[i] if i < len(obs_log) else None
                    battle_log[i]["action"] = (
                        [action_log[i], action_log[i]] if i < len(action_log) else None
                    )
    finally:
        battle_finish()

    return GameResult(winner=winner, turns=turns, battle_log=battle_log, truncated=truncated)


def write_battle_log(result: GameResult, path: Path | str) -> None:
    Path(path).write_text(json.dumps(result.battle_log))
