"""bench() and compare(): the two entry points issue #03 asks for.

Both reuse ptcg_sim.runner.play() (issue #01) for parallel throughput, and
both alternate seats to cancel first-player advantage (ptcg_sim.runner.play
always plays agent_a as player 0 for the whole batch on its own).
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import paths
from ..engine import Agent
from ..runner import play
from . import ledger
from .opponents import OPPONENTS, UNCOVERED_NOTE, UNCOVERED_WEIGHT, Opponent
from .stats import MatchupResult, MetaScore, SPRTConfig, SPRTState, pooled_meta_score, sprt_update, sprt_verdict


def bench(
    agent: Agent,
    deck: list[int],
    opponents: list[Opponent] | None = None,
    games_per_matchup: int = 400,
    n_workers: int | None = None,
    agent_name: str = "agent",
    ledger_path=ledger.DEFAULT_LEDGER_PATH,
) -> MetaScore:
    """Win rate against the weighted opponent pool, seats alternated per
    matchup to cancel first-player advantage.
    """
    opponents = OPPONENTS if opponents is None else opponents
    matchups: list[MatchupResult] = []

    for opp in opponents:
        half = games_per_matchup // 2
        r1 = play(agent, opp.agent, deck, opp.deck, n_games=half, n_workers=n_workers)
        r2 = play(opp.agent, agent, opp.deck, deck, n_games=games_per_matchup - half, n_workers=n_workers)
        matchups.append(
            MatchupResult(
                opponent=opp.name,
                weight=opp.weight,
                wins=r1.wins_a + r2.wins_b,
                losses=r1.wins_b + r2.wins_a,
                draws=r1.draws + r2.draws,
            )
        )

    meta = pooled_meta_score(matchups)

    ledger.append(
        {
            "kind": "bench",
            "agent": agent_name,
            "games_per_matchup": games_per_matchup,
            "covered_weight": meta.covered_weight,
            "uncovered_weight": UNCOVERED_WEIGHT,
            "score": meta.score,
            "sigma": meta.sigma,
            "matchups": [
                {"opponent": m.opponent, "weight": m.weight, "wins": m.wins, "losses": m.losses,
                 "draws": m.draws, "win_rate": m.win_rate, "ci": list(m.ci), "reliable": m.reliable}
                for m in matchups
            ],
        },
        path=ledger_path,
    )
    return meta


@dataclass
class CompareResult:
    verdict: str  # "accept" (agent_a better by >= effect_size), "reject" (no meaningful difference), "continue" (inconclusive within max_games)
    state: SPRTState
    config: SPRTConfig


def compare(
    agent_a: Agent,
    deck_a: list[int],
    agent_b: Agent,
    deck_b: list[int],
    config: SPRTConfig | None = None,
    batch_size: int = 100,
    max_games: int = 5000,
    n_workers: int | None = None,
    agent_a_name: str = "agent_a",
    agent_b_name: str = "agent_b",
    ledger_path=ledger.DEFAULT_LEDGER_PATH,
) -> CompareResult:
    """Sequential (SPRT) head-to-head between two agents, seats alternated
    every batch. Stops as soon as the verdict is no longer "continue", or
    once max_games is reached (whichever comes first).
    """
    config = config or SPRTConfig()
    state = SPRTState()

    while state.n_total < max_games:
        remaining = max_games - state.n_total
        this_batch = min(batch_size, remaining)
        half = this_batch // 2

        r1 = play(agent_a, agent_b, deck_a, deck_b, n_games=half, n_workers=n_workers, keep_games=True)
        for g in r1.games:
            if g.winner is None:
                continue
            a_win = None if g.winner == 2 else (g.winner == 0)
            state = sprt_update(state, config, a_win)

        r2 = play(agent_b, agent_a, deck_b, deck_a, n_games=this_batch - half, n_workers=n_workers, keep_games=True)
        for g in r2.games:
            if g.winner is None:
                continue
            a_win = None if g.winner == 2 else (g.winner == 1)
            state = sprt_update(state, config, a_win)

        verdict = sprt_verdict(state, config)
        if verdict != "continue":
            break

    verdict = sprt_verdict(state, config)
    result = CompareResult(verdict=verdict, state=state, config=config)

    ledger.append(
        {
            "kind": "compare",
            "agent_a": agent_a_name,
            "agent_b": agent_b_name,
            "verdict": verdict,
            "wins_a": state.wins_a,
            "wins_b": state.wins_b,
            "draws": state.draws,
            "n_total": state.n_total,
            "log_lr": state.log_lr,
            "boundary_crossed_at": state.boundary_crossed_at,
            "effect_size": config.effect_size,
            "min_games": config.min_games,
        },
        path=ledger_path,
    )
    return result
