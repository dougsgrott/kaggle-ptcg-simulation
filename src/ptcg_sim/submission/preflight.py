"""Local pre-flight checks for a submission, replicating what the community
"Submission Sanity Checker" / "reliable submission checklist" notebooks catch
before a real Kaggle submission would (see docs/issues/02-submission-pipeline.md).
"""

from __future__ import annotations

import os
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .. import paths

paths.ensure_cg_importable()

from cg.game import battle_finish, battle_select, battle_start  # noqa: E402

# battle_start's start_data.errorType, decoded (see godhand__en-submission-sanity-checker-0
# and CardImpl.h / SetupProc.h deck-legality checks in the vendored engine source).
DECK_ERROR_MESSAGES = {
    1: "unknown card id in the deck",
    2: "more than 4 copies of a non-basic-energy card",
    3: "no Basic Pokemon in the deck",
    4: "more than one ACE SPEC card",
}


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


@dataclass
class PreflightReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append(CheckResult(name, ok, detail))

    def print_summary(self) -> None:
        for c in self.checks:
            print(f"  [{'OK' if c.ok else 'FAIL'}] {c.name}: {c.detail}")


def check_deck_legal(deck: list[int]) -> CheckResult:
    if len(deck) != 60:
        return CheckResult("deck_legal", False, f"deck has {len(deck)} cards, needs exactly 60")
    obs, start = battle_start(deck, deck)
    if obs is not None:
        battle_finish()
        return CheckResult("deck_legal", True, "60 cards, engine accepted the deck")
    msg = DECK_ERROR_MESSAGES.get(start.errorType, f"unknown errorType {start.errorType}")
    return CheckResult("deck_legal", False, f"engine rejected the deck: {msg}")


def check_tar_structure(tar_path: Path | str) -> CheckResult:
    tar_path = Path(tar_path)
    if not tar_path.exists():
        return CheckResult("tar_structure", False, f"{tar_path} does not exist -- build it first")
    with tarfile.open(tar_path) as tar:
        names = tar.getnames()
    problems = []
    if "main.py" not in names:
        nested = [n for n in names if n.endswith("/main.py")]
        problems.append(
            f"main.py buried at '{nested[0]}', must be top-level" if nested else "no main.py in the archive"
        )
    if "deck.csv" not in names:
        problems.append("no top-level deck.csv in the archive")
    if not any(n == "cg" or n.startswith("cg/") for n in names):
        problems.append("no top-level cg/ folder in the archive")
    if problems:
        return CheckResult("tar_structure", False, "; ".join(problems))
    return CheckResult("tar_structure", True, "main.py, deck.csv, cg/ all present at top level")


def load_agent_like_kaggle(bundle_dir: Path | str) -> Callable[[dict], list[int]]:
    """Load bundle_dir/main.py exactly like the Kaggle harness: exec'd source,
    no __file__ in the namespace, agent dir on sys.path and cwd only during load.
    """
    bundle_dir = Path(bundle_dir).resolve()
    src = (bundle_dir / "main.py").read_text()
    ns: dict = {}
    cwd = os.getcwd()
    inserted = str(bundle_dir) not in sys.path
    if inserted:
        sys.path.insert(0, str(bundle_dir))
    try:
        os.chdir(bundle_dir)
        exec(compile(src, "main.py", "exec"), ns)
    finally:
        os.chdir(cwd)
        if inserted:
            sys.path.remove(str(bundle_dir))
    if "agent" not in ns or not callable(ns["agent"]):
        raise ValueError("main.py did not define a callable agent(obs)")
    return ns["agent"]


def check_agent_load(bundle_dir: Path | str) -> tuple[CheckResult, Callable | None]:
    try:
        agent = load_agent_like_kaggle(bundle_dir)
    except Exception as e:
        return CheckResult("agent_load", False, f"{type(e).__name__}: {e}"), None
    return CheckResult("agent_load", True, "main.py loaded via exec() with no __file__, defines agent()"), agent


def check_agent_survives(
    agent: Callable[[dict], list[int]],
    deck: list[int],
    opponent: Callable[[dict], list[int]],
    games: int = 20,
) -> CheckResult:
    """Play `games` full local games with `agent` alternating seats against
    `opponent`, asserting it never raises and never returns an illegal action.
    """
    crashes = 0
    illegal = 0
    max_ms = 0.0
    total_turns = 0

    for g in range(games):
        obs, start = battle_start(deck, deck)
        if obs is None:
            return CheckResult("agent_survives", False, f"game {g}: deck rejected mid-run (errorType {start.errorType})")
        my_seat = g % 2
        try:
            while obs["current"]["result"] < 0:
                if obs["current"]["yourIndex"] == my_seat:
                    select = obs["select"]
                    t0 = time.monotonic()
                    try:
                        move = agent(obs)
                        legal = (
                            isinstance(move, list)
                            and len(set(move)) == len(move)
                            and all(isinstance(i, int) and 0 <= i < len(select["option"]) for i in move)
                            and select["minCount"] <= len(move) <= select["maxCount"]
                        )
                        if not legal:
                            illegal += 1
                            move = list(range(select["minCount"]))
                    except Exception:
                        crashes += 1
                        move = list(range(select["minCount"]))
                    max_ms = max(max_ms, 1000 * (time.monotonic() - t0))
                else:
                    move = opponent(obs)
                obs = battle_select(move)
                total_turns += 1
        finally:
            battle_finish()

    if crashes or illegal:
        return CheckResult(
            "agent_survives",
            False,
            f"{games} games, {crashes} exceptions, {illegal} illegal actions "
            "(each would auto-lose that turn on Kaggle)",
        )
    return CheckResult(
        "agent_survives",
        True,
        f"{games} games (both seats), 0 exceptions, 0 illegal actions, "
        f"{total_turns} turns total, max call {max_ms:.1f}ms",
    )


def run_preflight(
    tar_path: Path | str,
    bundle_dir: Path | str,
    deck: list[int],
    opponent: Callable[[dict], list[int]],
    games: int = 20,
) -> PreflightReport:
    report = PreflightReport()
    report.checks.append(check_deck_legal(deck))
    report.checks.append(check_tar_structure(tar_path))
    load_result, agent = check_agent_load(bundle_dir)
    report.checks.append(load_result)
    if agent is not None:
        report.checks.append(check_agent_survives(agent, deck, opponent, games=games))
    else:
        report.add("agent_survives", False, "skipped -- agent failed to load")
    return report
