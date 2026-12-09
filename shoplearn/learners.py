"""The three functions from Lab 07: value iteration's backup, and Q-learning's choice and update."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One Bellman optimality lookahead for every (stock, order) pair.

    Args:
        p_next: ``P[a, s, s2]``, shape (actions, states, states).
        reward: Expected reward ``R[s, a]``, shape (states, actions).
        mask: True where the order fits, shape (states, actions). Not needed here: the
            driver ignores ``q`` on orders that do not fit.
        v: Current value of every stock level, shape (states,).
        gamma: Discount factor.

    Returns:
        ``q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]``, shape (states, actions).
    """
    expected_next = p_next @ v               # (actions, states): expected value of tomorrow's stock
    return reward + gamma * expected_next.T  # (states, actions)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a random order that fits, otherwise the best order that fits.

    Ties between equally good orders go to the smaller order (``argmax`` takes the first).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))               # explore
    return int(legal[np.argmax(q[state, legal])])   # exploit


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on ``q[state, action]``, in place. Nothing else in ``q`` changes.

    The target bootstraps from the best order that fits in ``next_state``.
    """
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
