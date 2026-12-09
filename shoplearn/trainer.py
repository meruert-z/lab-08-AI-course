"""Q-learning that can stop after any day and continue later exactly where it was.

The loop is the loop of ``run_q_learning`` in ``lab08_core``, split in two: ``Learner.fresh``
does what happens before the first day, ``Learner.train`` runs the days. Everything the next day
depends on lives in the ``Learner`` object, so saving that object and loading it again gives the
same table as never having stopped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from shoplearn import GAMMA
from shoplearn.lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What a training run is: the shop's fee, the seed and the learner's settings."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        if self.fee < 0:
            raise ValueError("fee must be an integer >= 0")
        if self.seed < 0:
            raise ValueError("seed must be an integer >= 0")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if math.isnan(self.half_life) or self.half_life <= 0:
            raise ValueError("half-life must be > 0 (inf allowed)")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")

    @property
    def params(self) -> ShopParams:
        return ShopParams(order_fixed_cost=self.fee)


class Learner:
    """The Q table plus everything the next day of training depends on."""

    def __init__(self, settings: Settings, q: np.ndarray, visits: np.ndarray, state: int,
                 env: InventoryEnv, agent_rng: np.random.Generator, days_trained: int) -> None:
        self.settings = settings
        self.q = q
        self.visits = visits
        self.state = state
        self.env = env
        self.agent_rng = agent_rng
        self.days_trained = days_trained
        self.mask = legal_mask(settings.params)

    @classmethod
    def fresh(cls, settings: Settings) -> Learner:
        """Day 0: the same seeds, table and first reset as ``run_q_learning``."""
        params = settings.params
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = InventoryEnv(params)
        mask = legal_mask(params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape)
        state, _ = env.reset(seed=env_seed)
        return cls(settings, q, visits, state, env, agent_rng, days_trained=0)

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop, updating the table after each one."""
        s = self.settings
        for _ in range(days):
            action = int(epsilon_greedy(self.q, self.state, s.epsilon, self.mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = s.alpha / (1.0 + self.visits[self.state, action] / s.half_life)
            self.visits[self.state, action] += 1
            q_update(self.q, self.state, action, reward, next_state, step, GAMMA, self.mask)
            self.state = next_state
            if terminated or truncated:
                self.state, _ = self.env.reset()  # no seed: the demand stream goes on
            self.days_trained += 1

    def rng_state(self) -> dict[str, Any]:
        """The exploration generator's state, as plain values."""
        return self.agent_rng.bit_generator.state
