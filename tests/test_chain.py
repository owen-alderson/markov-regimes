import numpy as np
import pytest

from markov_regimes.chain import expected_durations, stationary_distribution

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
