"""A Markov chain of regimes: how long they last, how common they are, and simulation.

Transition matrices have one row per regime today and one column per regime tomorrow,
so ``transition[i, j]`` is the probability of moving from regime i to regime j and
every row sums to 1.
"""

from __future__ import annotations

import numpy as np


def expected_durations(transition: np.ndarray) -> np.ndarray:
    """Average number of days each regime lasts once it starts: 1 / (1 - p_stay)."""
    return 1 / (1 - np.diag(transition))


def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    """Long-run share of days spent in each regime.

    This is the vector ``pi`` that a day's transition leaves unchanged:
    ``pi @ transition == pi``, with entries summing to 1.
    """
    n = len(transition)
    equations = np.vstack([transition.T - np.eye(n), np.ones(n)])
    return np.linalg.lstsq(equations, np.append(np.zeros(n), 1.0), rcond=None)[0]


def simulate_regimes(transition: np.ndarray, days: int, rng: np.random.Generator) -> np.ndarray:
    """A random path of regimes, one per day, starting from the long-run distribution."""
    n = len(transition)
    regimes = np.empty(days, dtype=int)
    regimes[0] = rng.choice(n, p=stationary_distribution(transition))
    for t in range(1, days):
        regimes[t] = rng.choice(n, p=transition[regimes[t - 1]])
    return regimes


def simulate_returns(
    regimes: np.ndarray, means: np.ndarray, vols: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Daily returns drawn from the normal distribution of each day's regime."""
    return rng.normal(np.asarray(means)[regimes], np.asarray(vols)[regimes])
