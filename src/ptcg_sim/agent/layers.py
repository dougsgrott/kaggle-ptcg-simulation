"""Individually-benchable heuristic layers (issue #05).

Each layer is `layer(ctx, option, index) -> float`: a score delta, 0.0 when
the layer has nothing to say about this option. `policy.py` sums every
layer's contribution on top of a `-index * EPSILON` base score, so with every
layer returning 0.0 the policy is exactly B1 (always the engine's
first-enumerated option) -- see docs/issues/05-baseline-agent.md for why that
default matters (a naive type-priority reorder loses to raw B1).

Only cg.api and stdlib are imported here -- this package ships as-is inside
the submission tarball (see src/ptcg_sim/submission/build.py), so it can't
depend on ptcg_sim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from cg.api import AreaType, CardData, CardType, EnergyType, Observation, Option, OptionType, PlayerState, Pokemon, SelectContext

from . import cards
from .state import AgentState

LETHAL_SCORE = 1_000_000.0
KO_SCORE = 50_000.0


@dataclass
class Context:
    obs: Observation
    me: int
    my_state: PlayerState
    op_state: PlayerState
    card_table: dict[int, CardData]
    attack_table: dict[int, object]
    state: AgentState


def get_card(obs: Observation, area: AreaType, index: int, player_index: int):
    ps = obs.current.players[player_index]
    if area == AreaType.DECK:
        return obs.select.deck[index]
    if area == AreaType.HAND:
        return ps.hand[index]
    if area == AreaType.DISCARD:
        return ps.discard[index]
    if area == AreaType.ACTIVE:
        return ps.active[index]
    if area == AreaType.BENCH:
        return ps.bench[index]
    if area == AreaType.PRIZE:
        return ps.prize[index]
    if area == AreaType.STADIUM:
        return obs.current.stadium[index]
    if area == AreaType.LOOKING:
        return obs.current.looking[index]
    return None


def _my_field(ctx: Context) -> list[Pokemon]:
    """Our Active (if any) followed by bench, matching option.inPlayIndex numbering."""
    field = []
    if ctx.my_state.active and ctx.my_state.active[0] is not None:
        field.append(ctx.my_state.active[0])
    field.extend(ctx.my_state.bench)
    return field


def _prize_value(ctx: Context, pokemon: Pokemon) -> int:
    data = ctx.card_table.get(pokemon.id)
    if data is None:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


def _damage_against(ctx: Context, attack_id: int, defender: Pokemon) -> int:
    """Damage `attack_id` would deal to `defender`, applying weakness (x2) /
    resistance (-30), same convention the vendored reference agents use.
    """
    attack = ctx.attack_table.get(attack_id)
    if attack is None:
        return 0
    damage = getattr(attack, "damage", 0) or 0
    defender_data = ctx.card_table.get(defender.id)
    if defender_data is None:
        return damage
    if defender_data.weakness is not None and defender_data.weakness == EnergyType.FIGHTING:
        damage *= 2
    elif defender_data.resistance is not None and defender_data.resistance == EnergyType.FIGHTING:
        damage = max(0, damage - 30)
    return damage


# ---------------------------------------------------------------------------
# Layer 1: prize-race arithmetic (lethal detection)
# ---------------------------------------------------------------------------

def lethal_detection(ctx: Context, option: Option, index: int) -> float:
    if option.type != OptionType.ATTACK:
        return 0.0
    op_active = ctx.op_state.active[0] if ctx.op_state.active else None
    if op_active is None:
        return 0.0
    damage = _damage_against(ctx, option.attackId, op_active)
    if damage <= 0 or damage < op_active.hp:
        return 0.0
    # This attack knocks out the opponent's Active. Lethal only if it also
    # empties their remaining prizes.
    if len(ctx.op_state.prize) <= _prize_value(ctx, op_active):
        return LETHAL_SCORE
    return KO_SCORE  # a real KO even if not game-ending is still very good


# ---------------------------------------------------------------------------
# Layer 2: energy attachment sequencing
# ---------------------------------------------------------------------------

def energy_sequencing(ctx: Context, option: Option, index: int) -> float:
    if option.type != OptionType.ATTACH:
        return 0.0
    card = get_card(ctx.obs, option.area, option.index, ctx.me)
    if card is None:
        return 0.0
    data = ctx.card_table.get(card.id)
    is_energy = data is not None and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY)
    if not is_energy:
        return 0.0

    target = get_card(ctx.obs, option.inPlayArea, option.inPlayIndex, ctx.me)
    if target is None or not isinstance(target, Pokemon):
        return 0.0

    energy_count = len(target.energies)
    score = 0.0
    if target.id == cards.MEGA_LUCARIO_EX:
        # 1 energy = Punishing Blow (130), 2 = Mega Brave (270). Both huge
        # relative to the rest of the deck -- prioritize this line hardest.
        score = 900.0 - energy_count * 100.0
    elif target.id == cards.RIOLU:
        score = 700.0 - energy_count * 100.0
    elif target.id in (cards.MAKUHITA, cards.HARIYAMA):
        score = 400.0 - energy_count * 80.0
    else:
        score = 50.0 - energy_count * 20.0

    if option.inPlayArea == AreaType.ACTIVE:
        score += 150.0  # tempo: an attacker that can act *this* turn is worth more
    return score


# ---------------------------------------------------------------------------
# Layer 3: evolution timing
# ---------------------------------------------------------------------------

def evolution_timing(ctx: Context, option: Option, index: int) -> float:
    if option.type != OptionType.EVOLVE:
        return 0.0
    pre = get_card(ctx.obs, option.inPlayArea, option.inPlayIndex, ctx.me)
    if pre is None:
        return 600.0  # unknown pre-evo: evolving is still good tempo by default
    if pre.id == cards.RIOLU:
        return 1000.0  # the deck's whole plan
    if pre.id == cards.MAKUHITA:
        return 700.0
    return 600.0


# ---------------------------------------------------------------------------
# Layer 4: retreat / KO-denial
# ---------------------------------------------------------------------------

def _best_bench_attacker(ctx: Context) -> Pokemon | None:
    best = None
    best_score = -1
    for p in ctx.my_state.bench:
        if p.id not in cards.ATTACKER_LINE:
            continue
        s = len(p.energies) * 10 + p.hp
        if s > best_score:
            best_score = s
            best = p
    return best


def retreat_ko_denial(ctx: Context, option: Option, index: int) -> float:
    if option.type == OptionType.RETREAT:
        active = ctx.my_state.active[0] if ctx.my_state.active else None
        if active is None:
            return 0.0
        hp_fraction = active.hp / max(active.maxHp, 1)
        bench_attacker = _best_bench_attacker(ctx)
        if hp_fraction <= 0.35 and bench_attacker is not None and len(bench_attacker.energies) >= 1:
            return 300.0  # save a nearly-dead attacker, bring in a loaded one
        return -50.0  # no reason to give up the Active for free otherwise

    if option.type == OptionType.CARD and ctx.obs.select.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        card = get_card(ctx.obs, option.area, option.index, option.playerIndex)
        if card is None or option.playerIndex != ctx.me or not isinstance(card, Pokemon):
            return 0.0
        # Bringing our own Pokemon active: prefer the healthiest loaded attacker.
        return len(card.energies) * 20.0 + card.hp * 0.5
    return 0.0


# ---------------------------------------------------------------------------
# Layer 5: Boss's Orders targeting
# ---------------------------------------------------------------------------

def _opponent_target_value(ctx: Context, pokemon: Pokemon) -> float:
    """How much we want to drag this specific opponent Pokemon into the Active
    spot: near-lethal from our current board beats raw prize value.
    """
    value = _prize_value(ctx, pokemon) * 100.0
    attacker = ctx.my_state.active[0] if ctx.my_state.active else None
    if attacker is not None:
        best_damage = 0
        data = ctx.card_table.get(attacker.id)
        if data is not None:
            for attack_id in data.attacks:
                best_damage = max(best_damage, _damage_against(ctx, attack_id, pokemon))
        if best_damage >= pokemon.hp:
            value += 500.0  # we can knock this out immediately once it's active
    value += len(pokemon.energies) * 10.0  # a more-invested Pokemon hurts more to drag out
    return value


def boss_orders_targeting(ctx: Context, option: Option, index: int) -> float:
    if option.type == OptionType.PLAY:
        card = get_card(ctx.obs, AreaType.HAND, option.index, ctx.me)
        if card is None or card.id != cards.BOSS_ORDERS:
            return 0.0
        if not ctx.op_state.bench:
            return -1.0  # nothing to drag out
        best = max(_opponent_target_value(ctx, p) for p in ctx.op_state.bench)
        return 200.0 if best >= 500.0 else 20.0  # only prioritize it when there's a real target

    if option.type == OptionType.CARD and option.playerIndex is not None and option.playerIndex != ctx.me:
        card = get_card(ctx.obs, option.area, option.index, option.playerIndex)
        if card is None or not isinstance(card, Pokemon):
            return 0.0
        if ctx.obs.select.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            return _opponent_target_value(ctx, card)
    return 0.0


# ---------------------------------------------------------------------------
# Layer 6: hand / resource management (discard choice, trainer priority)
# ---------------------------------------------------------------------------

_GIVE_UP_CONTEXTS = {
    SelectContext.DISCARD, SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM,
    SelectContext.DISCARD_CARD_OR_ATTACHED_CARD, SelectContext.DISCARD_ENERGY_CARD,
    SelectContext.DISCARD_ENERGY,
}
_KEY_CARDS = {cards.MEGA_LUCARIO_EX, cards.RIOLU, cards.PREMIUM_POWER_PRO, cards.BOSS_ORDERS, cards.HERO_CAPE}


def hand_management(ctx: Context, option: Option, index: int) -> float:
    if option.type == OptionType.CARD and ctx.obs.select.context in _GIVE_UP_CONTEXTS:
        card = get_card(ctx.obs, option.area, option.index, option.playerIndex)
        if card is None or option.playerIndex != ctx.me:
            return 0.0
        if card.id == cards.BASIC_FIGHTING_ENERGY:
            return 80.0  # 13 in the deck -- the most expendable resource by far
        if card.id in _KEY_CARDS:
            return -300.0
        return 0.0

    if option.type == OptionType.PLAY:
        card = get_card(ctx.obs, AreaType.HAND, option.index, ctx.me)
        if card is None:
            return 0.0
        if card.id == cards.PREMIUM_POWER_PRO:
            return 250.0  # the deck's main damage/consistency booster
        if card.id in (cards.CARMINE, cards.LILLIE_DETERMINATION):
            return 150.0  # draw supporters
        if card.id == cards.SWITCH:
            return 60.0
        if card.id == cards.GRAVITY_MOUNTAIN:
            return 40.0
        return 0.0

    if option.type == OptionType.ABILITY:
        return 120.0  # abilities are generally free value; no ability in this deck has a known downside
    return 0.0


# ---------------------------------------------------------------------------
# Layer 7: deck consistency (setup lead, search targets)
# ---------------------------------------------------------------------------

_SETUP_LEAD_PRIORITY = {cards.RIOLU: 3, cards.SOLROCK: 2, cards.MAKUHITA: 1, cards.LUNATONE: 0}


def deck_consistency(ctx: Context, option: Option, index: int) -> float:
    if option.type == OptionType.CARD and ctx.obs.select.context == SelectContext.SETUP_ACTIVE_POKEMON:
        card = get_card(ctx.obs, option.area, option.index, option.playerIndex)
        if card is None:
            return 0.0
        return float(_SETUP_LEAD_PRIORITY.get(card.id, 0))

    if option.type == OptionType.CARD and ctx.obs.select.context == SelectContext.TO_HAND:
        card = get_card(ctx.obs, option.area, option.index, option.playerIndex)
        if card is None or option.playerIndex != ctx.me:
            return 0.0
        field = _my_field(ctx)
        have_main_line = any(p.id in (cards.RIOLU, cards.MEGA_LUCARIO_EX) for p in field)
        have_secondary_line = any(p.id in (cards.MAKUHITA, cards.HARIYAMA) for p in field)
        if card.id == cards.RIOLU and not have_main_line:
            return 500.0  # get the main attacker line online first
        if card.id == cards.MAKUHITA and not have_secondary_line:
            return 300.0
        if card.id == cards.BASIC_FIGHTING_ENERGY:
            attached = sum(len(p.energies) for p in field)
            return 200.0 if attached == 0 else 50.0
        if card.id == cards.PREMIUM_POWER_PRO:
            return 150.0
        return 0.0
    return 0.0


ALL_LAYERS: dict[str, Callable[[Context, Option, int], float]] = {
    "lethal_detection": lethal_detection,
    "energy_sequencing": energy_sequencing,
    "evolution_timing": evolution_timing,
    "retreat_ko_denial": retreat_ko_denial,
    "boss_orders_targeting": boss_orders_targeting,
    "hand_management": hand_management,
    "deck_consistency": deck_consistency,
}

# Layers that survived incremental SPRT gating against the previous cumulative
# version (ptcg-compare, effect_size=3pp, same Lucario deck both sides) --
# see docs/issues/05-baseline-agent.md for the numbers. energy_sequencing was
# rejected in isolation (added right after lethal_detection alone, 48.6%) but
# accepted once re-tested on top of the other three (55.7%) -- an ordering
# effect, kept in after the re-test. hand_management is still registered
# above (individually benchable, a reasonable base for future iteration) but
# stayed out of the shipped default: rejected both times it was tested
# (45.0%, then 47.1% on top of the rest).
DEFAULT_LAYERS = [
    "lethal_detection",
    "evolution_timing",
    "retreat_ko_denial",
    "boss_orders_targeting",
    "energy_sequencing",
    "deck_consistency",
]
