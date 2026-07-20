"""The scoring policy: combines layers.py into an agent(obs_dict) -> list[int].

Only cg.api and stdlib -- this ships as-is inside the submission tarball.
"""

from __future__ import annotations

from cg.api import CardData, Observation, to_observation_class

from . import layers
from .state import AgentState

# With every layer returning 0.0, sorting by -index * EPSILON reproduces the
# engine's own option order exactly -- i.e. the policy defaults to B1. Every
# layer score used in layers.py is >= tens of points, so EPSILON only ever
# breaks ties between equally-scored options, never overrides a real layer.
EPSILON = 1e-6

_card_table: dict[int, CardData] | None = None
_attack_table: dict[int, object] | None = None


def _tables():
    """Card/attack metadata, fetched once per process (native-library call)."""
    global _card_table, _attack_table
    if _card_table is None:
        from cg.api import all_attack, all_card_data

        _card_table = {c.cardId: c for c in all_card_data()}
        _attack_table = {a.attackId: a for a in all_attack()}
    return _card_table, _attack_table


class Policy:
    """Callable agent(obs_dict) -> list[int], plain class (not a closure) so it
    stays picklable for ptcg_sim.runner's multiprocessing pool -- a bare
    closure from a factory function isn't.
    """

    def __init__(self, deck: list[int], layer_names: list[str] | None = None):
        self.deck = deck
        names = list(layers.ALL_LAYERS.keys()) if layer_names is None else layer_names
        self.layer_names = names
        self.state = AgentState()

    def __call__(self, obs_dict: dict) -> list[int]:
        if obs_dict.get("select") is None:
            return self.deck

        active_layers = [layers.ALL_LAYERS[name] for name in self.layer_names]
        obs: Observation = to_observation_class(obs_dict)
        select = obs.select
        me = obs.current.yourIndex
        self.state.begin_turn_if_new(obs.current.turn)

        card_table, attack_table = _tables()
        ctx = layers.Context(
            obs=obs,
            me=me,
            my_state=obs.current.players[me],
            op_state=obs.current.players[1 - me],
            card_table=card_table,
            attack_table=attack_table,
            state=self.state,
        )

        scores = []
        for i, option in enumerate(select.option):
            score = -i * EPSILON
            for layer in active_layers:
                score += layer(ctx, option, i)
            scores.append(score)

        # Always take exactly maxCount, highest score first -- maxCount is
        # always >= minCount (see cg.api.SelectData), so this alone satisfies
        # both bounds. In particular, with every layer contributing 0.0 this
        # reproduces B1 exactly: order == [0, 1, ..., n-1], so the result is
        # range(maxCount), same as ptcg_sim.agents.first_n_agent.
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return order[: select.maxCount]


def make_agent(deck: list[int], layer_names: list[str] | None = None) -> Policy:
    """layer_names restricts which heuristic layers are active (for
    incremental A/B testing -- see docs/issues/05-baseline-agent.md); None
    means all of them.
    """
    return Policy(deck, layer_names)
