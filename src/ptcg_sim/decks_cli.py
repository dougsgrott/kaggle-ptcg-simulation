"""Compare every deck in data/decks/ under a common pilot, using the #03 bench
against the real opponent pool (issue #04's "same policy, isolate the deck
variable" requirement).

    uv run ptcg-deck-bench
    uv run ptcg-deck-bench --games-per-matchup 400 --pilot b1
"""

from __future__ import annotations

import argparse

from .agents import first_n_agent, random_agent
from .bench.evaluate import bench

PILOTS = {"b1": first_n_agent, "random": random_agent}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-matchup", type=int, default=400)
    parser.add_argument("--pilot", choices=list(PILOTS), default="b1")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    from . import decks

    records = decks.load_all()
    pilot = PILOTS[args.pilot]

    results = []
    for r in records:
        meta = bench(
            pilot, r.cards,
            games_per_matchup=args.games_per_matchup,
            n_workers=args.workers,
            agent_name=f"{args.pilot}+{r.slug}",
        )
        results.append((r, meta))
        print(f"{r.slug:<24} META={meta.score:6.1%} +/- {meta.sigma:5.1%}  ({r.archetype})")

    results.sort(key=lambda t: t[1].score, reverse=True)
    print(f"\nRanking (pilot={args.pilot}, {args.games_per_matchup} games/matchup):")
    for rank, (r, meta) in enumerate(results, 1):
        print(f"  {rank}. {r.slug:<24} META={meta.score:6.1%} +/- {meta.sigma:5.1%}")


if __name__ == "__main__":
    main()
