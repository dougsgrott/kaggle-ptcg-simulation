"""Cross-turn state for the policy.

Everything about the current board (our hand, discard, active/bench, damage)
is fully visible in every observation and is re-derived fresh each call --
none of it needs persistence, which is why the layers in layers.py don't
carry a "plan" the way the vendored reference agent does
(src/ptcg_sim/bench/opponents/lucario.py's module-level `plan`/`pre_turn`
globals) and instead just recompute from the current observation every time.
That also sidesteps the cross-game state leakage risk noted in
docs/engine-notes.md: a global left over from a previous game, in a process
that plays many games back to back, bleeding into the first decision of the
next one.

What *does* need real cross-turn memory is anything not recoverable from a
single observation -- primarily what's been revealed about the opponent's
hidden cards (hand/deck/prizes) via `obs.logs` over the course of the game.
Full use of that (a proper belief model over what the opponent is holding)
is issue #07's job (opponent archetype identification); this just keeps the
minimal turn-boundary bookkeeping a future layer would build on, and gives
every policy instance its own state object rather than sharing globals.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentState:
    turn: int = -1
    opponent_revealed_card_ids: set[int] = field(default_factory=set)

    def begin_turn_if_new(self, current_turn: int) -> bool:
        """Returns True the first time a given turn number is seen."""
        if current_turn != self.turn:
            self.turn = current_turn
            return True
        return False

    def note_opponent_card(self, card_id: int) -> None:
        self.opponent_revealed_card_ids.add(card_id)
