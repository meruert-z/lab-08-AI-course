"""The part that remembers: training in pieces must equal training in one go."""

import numpy as np
import pytest

from shoplearn import GAMMA
from shoplearn.lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import Learner, Settings


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table the supplied ``run_q_learning`` builds (it does not return it, so we catch it)."""
    seen = {}

    def spy_update(q, *rest):
        seen["q"] = q
        q_update(q, *rest)

    run_q_learning(ShopParams(order_fixed_cost=settings.fee), GAMMA, days, settings.seed,
                   epsilon_greedy, spy_update, settings.alpha, settings.half_life,
                   settings.epsilon)
    return seen["q"]


def trained(settings: Settings, days: int) -> Learner:
    learner = Learner.fresh(settings)
    learner.train(days)
    return learner


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 250),                       # crosses two 100-day episode ends
    (Settings(fee=200, seed=7), 1_000),
    (Settings(fee=50, seed=3, alpha=0.3, half_life=float("inf"), epsilon=0.5), 333),
    (Settings(fee=100, seed=1, epsilon=0.0), 100),        # ends exactly on an episode end
])
def test_fresh_training_equals_run_q_learning(settings, days):
    assert np.array_equal(trained(settings, days).q, reference_q(settings, days))


@pytest.mark.parametrize("pieces", [(1, 299), (99, 201), (100, 200), (37, 63, 200)])
def test_training_in_pieces_equals_one_go(pieces):
    learner = Learner.fresh(Settings(fee=200, seed=5))
    for days in pieces:
        learner.train(days)
    whole = trained(Settings(fee=200, seed=5), sum(pieces))
    assert learner.q.tobytes() == whole.q.tobytes()
    assert learner.days_trained == sum(pieces)


def test_same_settings_same_table():
    a = trained(Settings(fee=100, seed=4), 400)
    b = trained(Settings(fee=100, seed=4), 400)
    assert a.q.tobytes() == b.q.tobytes()


def test_different_seeds_give_different_tables():
    assert not np.array_equal(trained(Settings(fee=100, seed=4), 400).q,
                              trained(Settings(fee=100, seed=5), 400).q)


@pytest.mark.parametrize("bad", [dict(fee=-1, seed=0), dict(fee=0, seed=-1),
                                 dict(fee=0, seed=0, alpha=0.0), dict(fee=0, seed=0, alpha=1.5),
                                 dict(fee=0, seed=0, half_life=0.0),
                                 dict(fee=0, seed=0, half_life=float("nan")),
                                 dict(fee=0, seed=0, epsilon=-0.1)])
def test_settings_outside_range_are_rejected(bad):
    with pytest.raises(ValueError):
        Settings(**bad)
