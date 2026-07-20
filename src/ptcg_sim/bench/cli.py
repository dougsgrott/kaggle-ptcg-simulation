"""CLI entry points for issue #03's bench:

    uv run ptcg-bench --agent b1
    uv run ptcg-bench --agent module.path:agent --deck path/to/deck.csv --games-per-matchup 400

    uv run ptcg-compare --agent-a b1 --agent-b random
    uv run ptcg-compare --agent-a module.path:agent --deck-a path/to/deck.csv --agent-b b1

"agent" arguments accept either a preset name (b1, random, submission) or an
importable "module.path:function_name" reference.
"""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

from .. import paths
from ..agents import first_n_agent, random_agent
from ..engine import load_deck
from .evaluate import bench, compare
from .opponents import UNCOVERED_NOTE, UNCOVERED_WEIGHT
from .stats import NOISE_FLOOR_AT_1200, SPRTConfig

PRESET_AGENTS = {
    "b1": first_n_agent,
    "random": random_agent,
}


def _resolve_agent(spec: str):
    if spec in PRESET_AGENTS:
        return PRESET_AGENTS[spec]
    if spec == "submission":
        # The bundled submission main.py reads deck.csv relative to cwd at import
        # time (matching how Kaggle loads it) -- chdir into its bundle dir for
        # the import so that resolves instead of falling through to the
        # /kaggle_simulations/agent/ path (which won't exist locally).
        from .. import submission as _submission_pkg

        bundle_dir = Path(_submission_pkg.__file__).resolve().parent / "agent_bundle"
        cwd = os.getcwd()
        try:
            os.chdir(bundle_dir)
            from ..submission.agent_bundle.main import agent as submission_agent
        finally:
            os.chdir(cwd)
        return submission_agent
    if ":" not in spec:
        raise SystemExit(f"unknown agent preset {spec!r}; use one of {list(PRESET_AGENTS)} or 'module.path:function'")
    module_name, func_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def _default_deck() -> list[int]:
    return load_deck(paths.sample_deck_csv())


def bench_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True, help="preset (b1, random, submission) or 'module.path:function'")
    parser.add_argument("--deck", type=str, default=None, help="deck.csv path; defaults to the official sample deck")
    parser.add_argument("--games-per-matchup", type=int, default=400)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    agent = _resolve_agent(args.agent)
    deck = load_deck(args.deck) if args.deck else _default_deck()

    print(f"Benching {args.agent!r} against the opponent pool ({args.games_per_matchup} games/matchup) ...")
    meta = bench(agent, deck, games_per_matchup=args.games_per_matchup, n_workers=args.workers, agent_name=args.agent)

    print(f"\n{'opponent':<12} {'weight':>7} {'n':>6} {'win rate':>10} {'95% CI':>18} {'reliable':>9}")
    for m in meta.matchups:
        lo, hi = m.ci
        reliable = "yes" if m.reliable else f"NO (<{m.n} of 400)"
        print(f"{m.opponent:<12} {m.weight:>6.0%} {m.n:>6} {m.win_rate:>9.1%} [{lo:6.1%}, {hi:6.1%}] {reliable:>9}")

    print(f"\nMETA score: {meta.score:.1%} +/- {meta.sigma:.1%} (sigma)")
    print(f"Field coverage: {meta.covered_weight:.0%} covered, {UNCOVERED_WEIGHT:.0%} uncovered -- {UNCOVERED_NOTE}")
    if meta.any_unreliable:
        print("WARNING: at least one matchup is under the 400-game reliability floor -- treat the META score as provisional.")


def compare_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-a", required=True)
    parser.add_argument("--agent-b", required=True)
    parser.add_argument("--deck-a", type=str, default=None)
    parser.add_argument("--deck-b", type=str, default=None)
    parser.add_argument("--effect-size", type=float, default=0.03, help="minimum meaningful edge for agent_a (win-rate points); default 3pp, above the ~1.4pp noise floor at N=1200")
    parser.add_argument("--max-games", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    if args.effect_size <= NOISE_FLOOR_AT_1200:
        print(f"WARNING: --effect-size {args.effect_size:.1%} is at/below the ~{NOISE_FLOOR_AT_1200:.1%} noise floor at N=1200 -- this test may never resolve.")

    agent_a = _resolve_agent(args.agent_a)
    agent_b = _resolve_agent(args.agent_b)
    deck_a = load_deck(args.deck_a) if args.deck_a else _default_deck()
    deck_b = load_deck(args.deck_b) if args.deck_b else _default_deck()

    config = SPRTConfig(effect_size=args.effect_size)
    print(f"Comparing {args.agent_a!r} vs {args.agent_b!r} (SPRT, effect_size={args.effect_size:.1%}, min_games={config.min_games}) ...")
    result = compare(
        agent_a, deck_a, agent_b, deck_b,
        config=config, batch_size=args.batch_size, max_games=args.max_games, n_workers=args.workers,
        agent_a_name=args.agent_a, agent_b_name=args.agent_b,
    )

    s = result.state
    print(f"\n{args.agent_a}: {s.wins_a} wins, {args.agent_b}: {s.wins_b} wins, draws: {s.draws} (n={s.n_total})")
    print(f"log-likelihood-ratio: {s.log_lr:.2f} (accept >= {config.upper_bound:.2f}, reject <= {config.lower_bound:.2f})")
    if s.boundary_crossed_at is not None:
        print(f"LR boundary first crossed at game {s.boundary_crossed_at} (verdict still gated on the {config.min_games}-game floor)")
    print(f"\nVERDICT: {result.verdict.upper()}", end=" ")
    if result.verdict == "accept":
        print(f"-- {args.agent_a} confirmed better by >= {args.effect_size:.1%}")
    elif result.verdict == "reject":
        print("-- no meaningful difference detected")
    else:
        print(f"-- inconclusive after {s.n_total} games; run more (max_games={args.max_games})")


if __name__ == "__main__":
    bench_main()
