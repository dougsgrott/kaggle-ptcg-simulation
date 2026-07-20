"""Parallel game-batch driver.

The engine can only run one battle at a time per process (see `ptcg_sim.engine`),
so batches of games are parallelized across OS processes instead of threads.
`libcg.so` is known to leak memory across repeated `battle_start` calls (see
docs/engine-notes.md), so worker processes are recycled every
`games_per_worker` games via `maxtasksperchild` rather than living for the
whole batch.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field

from .engine import Agent, GameResult, play_one_game


@dataclass
class RunResult:
    n_games: int
    wins_a: int
    wins_b: int
    draws: int
    errors: int
    total_turns: int
    games: list[GameResult] = field(default_factory=list)

    @property
    def decided_games(self) -> int:
        return self.wins_a + self.wins_b

    @property
    def win_rate_a(self) -> float:
        return self.wins_a / self.decided_games if self.decided_games else float("nan")

    @property
    def win_rate_b(self) -> float:
        return self.wins_b / self.decided_games if self.decided_games else float("nan")


def _play_worker(args: tuple) -> GameResult:
    agent_a, agent_b, deck_a, deck_b, collect_log = args
    return play_one_game(agent_a, agent_b, deck_a, deck_b, collect_log)


def play(
    agent_a: Agent,
    agent_b: Agent,
    deck_a: list[int],
    deck_b: list[int],
    n_games: int,
    n_workers: int | None = None,
    games_per_worker: int = 200,
    collect_log: bool = False,
    keep_games: bool = False,
) -> RunResult:
    """Play n_games between agent_a and agent_b (always as player 0 / player 1) and
    return aggregate results.
    """
    n_workers = n_workers or mp.cpu_count()
    tasks = [(agent_a, agent_b, deck_a, deck_b, collect_log) for _ in range(n_games)]

    wins_a = wins_b = draws = errors = total_turns = 0
    games: list[GameResult] = []

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers, maxtasksperchild=games_per_worker) as pool:
        for result in pool.imap_unordered(_play_worker, tasks):
            if result.winner is None:
                errors += 1
            elif result.winner == 0:
                wins_a += 1
            elif result.winner == 1:
                wins_b += 1
            else:
                draws += 1
            total_turns += result.turns
            if keep_games:
                games.append(result)

    return RunResult(
        n_games=n_games,
        wins_a=wins_a,
        wins_b=wins_b,
        draws=draws,
        errors=errors,
        total_turns=total_turns,
        games=games,
    )
