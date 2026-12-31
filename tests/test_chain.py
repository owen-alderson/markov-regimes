import numpy as np
import pytest

from markov_regimes.chain import expected_durations, simulate_regimes, stationary_distribution

# Calm days are followed by calm days 98% of the time, turbulent by turbulent 95%.
TRANSITION = np.array([[0.98, 0.02], [0.05, 0.95]])


def test_expected_durations():
    assert expected_durations(TRANSITION) == pytest.approx([50, 20])


def test_stationary_distribution_matches_the_two_state_formula():
    # Closed form: each regime's share is proportional to the chance of entering it.
    assert stationary_distribution(TRANSITION) == pytest.approx([0.05 / 0.07, 0.02 / 0.07])


def test_stationary_distribution_is_where_the_chain_ends_up():
    long_run = np.linalg.matrix_power(TRANSITION, 1000)
    assert long_run[0] == pytest.approx(stationary_distribution(TRANSITION))
    assert long_run[1] == pytest.approx(stationary_distribution(TRANSITION))


def test_simulated_regimes_switch_at_the_given_rates():
    regimes = simulate_regimes(TRANSITION, 100_000, np.random.default_rng(0))
    today, tomorrow = regimes[:-1], regimes[1:]
    for i in range(2):
        observed = np.bincount(tomorrow[today == i], minlength=2) / np.sum(today == i)
        assert observed == pytest.approx(TRANSITION[i], abs=0.005)


def test_simulation_is_reproducible():
    first = simulate_regimes(TRANSITION, 500, np.random.default_rng(7))
    second = simulate_regimes(TRANSITION, 500, np.random.default_rng(7))
    assert np.array_equal(first, second)
