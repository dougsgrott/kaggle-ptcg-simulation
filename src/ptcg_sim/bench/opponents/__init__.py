"""The meta-weighted opponent pool for issue #03's bench.

Field weights are the 2026-07-12 meta snapshot (docs/ROADMAP.md): Lucario
~42%, Crustle ~15%, Trevenant ~15%, Bellibolt ~8%, other ~10% (the source
estimate's own figures sum to ~90%, not 100 -- treated as approximate, not
rebalanced here).

Three archetypes have a verified, non-obfuscated agent+deck pair (see
docs/issues/03-evaluation-harness.md for how each was sourced and validated):
Lucario, Crustle, Bellibolt -- together COVERED_WEIGHT of the field. Trevenant
and the true "other" bucket have no available source and are UNCOVERED_WEIGHT
of the field; every bench report surfaces this rather than silently
renormalizing over the gap. Closing it is issue #06's job (real top-ladder
decklists from replay mining).
"""

from dataclasses import dataclass
from typing import Callable

from . import bellibolt, crustle, lucario


@dataclass(frozen=True)
class Opponent:
    name: str
    weight: float  # fraction of field this archetype represents
    agent: Callable[[dict], list[int]]
    deck: list[int]


OPPONENTS: list[Opponent] = [
    Opponent("lucario", 0.42, lucario.agent, lucario.DECK),
    Opponent("crustle", 0.15, crustle.agent, crustle.DECK),
    Opponent("bellibolt", 0.08, bellibolt.agent, bellibolt.DECK),
]

COVERED_WEIGHT = sum(o.weight for o in OPPONENTS)  # 0.65
UNCOVERED_WEIGHT = 1.0 - COVERED_WEIGHT  # 0.35: trevenant (~15%) + other (~10%) + ~10% source rounding
UNCOVERED_NOTE = (
    "trevenant (~15% field weight) and the generic 'other' bucket (~10%) have no "
    "verified non-obfuscated agent+deck source yet -- see docs/issues/03-evaluation-harness.md. "
    "Refresh this pool once #06 (replay mining) produces real top-ladder decklists."
)
