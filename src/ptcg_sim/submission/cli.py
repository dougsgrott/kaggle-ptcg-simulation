"""One-command build + pre-flight for the submission tarball.

    uv run ptcg-build-submission
    uv run ptcg-build-submission --out submissions/2026-07-20-first-index-baseline/submission.tar.gz
"""

import argparse
from pathlib import Path

from ..agents import random_agent
from ..engine import load_deck
from .build import AGENT_BUNDLE_DIR, build_submission
from .preflight import run_preflight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default="submission.tar.gz")
    parser.add_argument("--games", type=int, default=20, help="local games to smoke-test the loaded agent with")
    args = parser.parse_args()

    out_path = Path(args.out)
    print(f"Building {out_path} from {AGENT_BUNDLE_DIR} ...")
    build_submission(out_path)
    print(f"Built {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")

    deck = load_deck(AGENT_BUNDLE_DIR / "deck.csv")
    print(f"Running pre-flight ({args.games} local games vs random_agent) ...")
    report = run_preflight(out_path, AGENT_BUNDLE_DIR, deck, random_agent, games=args.games)
    report.print_summary()

    if not report.ok:
        raise SystemExit("pre-flight FAILED -- do not submit this tarball")
    print("pre-flight PASSED")


if __name__ == "__main__":
    main()
