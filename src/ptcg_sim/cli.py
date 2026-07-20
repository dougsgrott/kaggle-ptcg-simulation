"""Command-line smoke test for the local engine harness.

    uv run ptcg-play --games 1000
    uv run python -m ptcg_sim.cli --games 1000 --log-one game.json

Plays `first_n_agent` (always picks option 0, the "B1" heuristic) against
`random_agent` on the official sample deck and prints win rates. Per the
community post-mortems in docs/ROADMAP.md, B1 should beat random roughly
88-90% of the time -- this doubles as a sanity check that the engine is wired
correctly, not just that it runs.
"""

import argparse
import time

from . import paths
from .agents import first_n_agent, random_agent
from .engine import load_deck, play_one_game, write_battle_log
from .runner import play


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--games-per-worker", type=int, default=200, help="worker restart cadence (libcg.so leak mitigation)")
    parser.add_argument("--log-one", type=str, default=None, help="play one extra game and dump its visualizer JSON here")
    args = parser.parse_args()

    deck = load_deck(paths.sample_deck_csv())

    print(f"Playing {args.games} games: first_n_agent (B1) vs random_agent ...")
    start = time.monotonic()
    result = play(
        first_n_agent,
        random_agent,
        deck,
        deck,
        n_games=args.games,
        n_workers=args.workers,
        games_per_worker=args.games_per_worker,
    )
    elapsed = time.monotonic() - start

    print(f"Done in {elapsed:.1f}s ({args.games / elapsed:.1f} games/s)")
    print(f"  B1 (player A):     {result.wins_a} wins ({result.win_rate_a:.1%} of decided games)")
    print(f"  random (player B): {result.wins_b} wins ({result.win_rate_b:.1%} of decided games)")
    print(f"  draws: {result.draws}, errors: {result.errors}")
    print(f"  avg turns/game: {result.total_turns / args.games:.1f}")

    if args.log_one:
        print(f"Playing one more game with battle-log capture -> {args.log_one}")
        one = play_one_game(first_n_agent, random_agent, deck, deck, collect_log=True)
        write_battle_log(one, args.log_one)


if __name__ == "__main__":
    main()
