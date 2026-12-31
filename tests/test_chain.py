import numpy as np
import pytest

from markov_regimes.chain import (
    expected_durations,
    simulate_regimes,
    simulate_returns,
    stationary_distribution,
)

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


def test_returns_have_the_mean_and_volatility_of_their_regime():
    rng = np.random.default_rng(1)
    regimes = simulate_regimes(TRANSITION, 100_000, rng)
    returns = simulate_returns(regimes, [0.0008, -0.0010], [0.007, 0.020], rng)
    for i, (mean, vol) in enumerate([(0.0008, 0.007), (-0.0010, 0.020)]):
        in_regime = returns[regimes == i]
        assert in_regime.mean() == pytest.approx(mean, abs=4 * vol / np.sqrt(len(in_regime)))
        assert in_regime.std() == pytest.approx(vol, rel=0.02)


def test_switching_regimes_create_volatility_clustering_and_fat_tails():
    rng = np.random.default_rng(2)
    regimes = simulate_regimes(TRANSITION, 100_000, rng)
    returns = simulate_returns(regimes, [0, 0], [0.007, 0.020], rng)
    squared = returns**2

    def autocorrelation(x):
        return np.corrcoef(x[:-1], x[1:])[0, 1]

    kurtosis = np.mean(returns**4) / np.mean(squared) ** 2
    assert abs(autocorrelation(returns)) < 0.02  # direction is unpredictable
    assert autocorrelation(squared) > 0.15  # but big moves follow big moves
    assert kurtosis > 4  # a single normal distribution has 3
