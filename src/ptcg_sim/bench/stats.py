"""Statistical discipline layer for the bench (issue #03).

Encodes the hard-won lesson from the community post-mortems (docs/ROADMAP.md,
docs/issues/03-evaluation-harness.md): this engine has no RNG seed, so every
A/B is an independent-sample comparison, and results below a few hundred
games per matchup are noise, not signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Below this many games in a matchup, don't trust the win rate at all.
MIN_RELIABLE_GAMES = 400

# The measured noise floor at N=1,200/arm (see docs/ROADMAP.md fact #3):
# sigma ~= sqrt(0.5*0.5/1200) ~= 1.4pp. Any "accept" threshold for a real
# effect must clear this by a comfortable margin.
NOISE_FLOOR_AT_1200 = math.sqrt(0.5 * 0.5 / 1200)


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. More reliable than the
    normal approximation at the game counts this engine can realistically
    produce, and it doesn't produce out-of-[0,1] bounds.
    """
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (center - spread) / denom), min(1.0, (center + spread) / denom))


@dataclass
class MatchupResult:
    opponent: str
    weight: float
    wins: int
    losses: int
    draws: int

    @property
    def n(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def decided(self) -> int:
        return self.wins + self.losses

    @property
    def win_rate(self) -> float:
        return self.wins / self.decided if self.decided else float("nan")

    @property
    def ci(self) -> tuple[float, float]:
        return wilson_interval(self.wins, self.decided)

    @property
    def reliable(self) -> bool:
        return self.n >= MIN_RELIABLE_GAMES


@dataclass
class MetaScore:
    score: float
    sigma: float
    covered_weight: float
    matchups: list[MatchupResult] = field(default_factory=list)

    @property
    def any_unreliable(self) -> bool:
        return any(not m.reliable for m in self.matchups)


def pooled_meta_score(matchups: list[MatchupResult]) -> MetaScore:
    """Field-weighted win rate across matchups, renormalized only over the
    opponents actually present in `matchups` (the caller is responsible for
    surfacing the *uncovered* field weight separately -- see
    ptcg_sim.bench.opponents.UNCOVERED_WEIGHT -- this function never hides it).
    """
    total_weight = sum(m.weight for m in matchups)
    if total_weight == 0 or not matchups:
        return MetaScore(score=float("nan"), sigma=float("nan"), covered_weight=0.0, matchups=matchups)

    score = 0.0
    variance = 0.0
    for m in matchups:
        w = m.weight / total_weight
        p = m.win_rate
        score += w * p
        if m.decided > 0:
            variance += (w ** 2) * (p * (1 - p) / m.decided)
    return MetaScore(score=score, sigma=math.sqrt(variance), covered_weight=total_weight, matchups=matchups)


@dataclass
class SPRTState:
    wins_a: int = 0
    wins_b: int = 0
    draws: int = 0
    log_lr: float = 0.0
    boundary_crossed_at: int | None = None  # game count when the LR boundary was first crossed

    @property
    def n_decided(self) -> int:
        return self.wins_a + self.wins_b

    @property
    def n_total(self) -> int:
        return self.wins_a + self.wins_b + self.draws


@dataclass
class SPRTConfig:
    effect_size: float = 0.03  # minimum meaningful edge for agent_a, in win-rate points; > NOISE_FLOOR_AT_1200
    alpha: float = 0.05  # false-accept rate
    beta: float = 0.05  # false-reject rate
    min_games: int = MIN_RELIABLE_GAMES  # hard floor: no verdict before this many decided games, regardless of the LR

    @property
    def p0(self) -> float:
        return 0.5

    @property
    def p1(self) -> float:
        return 0.5 + self.effect_size

    @property
    def upper_bound(self) -> float:
        return math.log((1 - self.beta) / self.alpha)

    @property
    def lower_bound(self) -> float:
        return math.log(self.beta / (1 - self.alpha))


def sprt_update(state: SPRTState, config: SPRTConfig, a_win: bool | None) -> SPRTState:
    """Fold one game's outcome into the running SPRT state. a_win is True if
    agent_a won, False if agent_b won, None for a draw (draws don't move the
    likelihood ratio, but do count towards n_total).
    """
    if a_win is True:
        state.wins_a += 1
        state.log_lr += math.log(config.p1 / config.p0)
    elif a_win is False:
        state.wins_b += 1
        state.log_lr += math.log((1 - config.p1) / (1 - config.p0))
    else:
        state.draws += 1

    if state.boundary_crossed_at is None and (
        state.log_lr >= config.upper_bound or state.log_lr <= config.lower_bound
    ):
        state.boundary_crossed_at = state.n_total

    return state


def sprt_verdict(state: SPRTState, config: SPRTConfig) -> str:
    """Returns "accept" (agent_a confirmed better by >= effect_size),
    "reject" (no meaningful difference confirmed -- this is also the correct
    outcome for an agent compared against itself), or "continue" (not enough
    evidence yet). Never returns accept/reject before config.min_games decided
    games, even if the log-likelihood-ratio boundary was already crossed --
    see docs/issues/03-evaluation-harness.md's hard policy.
    """
    if state.n_decided < config.min_games:
        return "continue"
    if state.log_lr >= config.upper_bound:
        return "accept"
    if state.log_lr <= config.lower_bound:
        return "reject"
    return "continue"
