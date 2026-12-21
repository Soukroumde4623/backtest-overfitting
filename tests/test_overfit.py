from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from overfit import inference as inf
from overfit.strategies import positions, strategy_returns


@pytest.fixture(scope="module")
def prices():
    r = np.random.default_rng(0).normal(0.0003, 0.011, 1500)
    return pd.Series(
        100 * np.cumprod(1 + r), index=pd.bdate_range("2010-01-01", periods=1500)
    )


# Strategies


def test_positions_do_not_use_the_future(prices):
    shocked = prices.copy()
    shocked.iloc[1001:] *= np.random.default_rng(1).uniform(0.5, 2, 499)
    pd.testing.assert_frame_equal(
        positions(prices).iloc[:1001], positions(shocked).iloc[:1001]
    )


def test_returns_follow_the_position_decided_two_days_before(prices):
    name = "Momentum 21 long/short"
    held = positions(prices)[name]
    net = strategy_returns(prices, cost_bps=10)[name]
    day = net.index[200]
    t = prices.index.get_loc(day)
    trade = abs(held.iloc[t - 2] - held.iloc[t - 3])
    expected = (
        held.iloc[t - 2] * (prices.iloc[t] / prices.iloc[t - 1] - 1) - trade * 0.001
    )
    assert net.loc[day] == pytest.approx(expected)
    assert set(held.dropna().unique()) == {-1.0, 1.0}


# Sharpe ratios


def test_probabilistic_sharpe_is_calibrated_on_normal_returns():
    rng = np.random.default_rng(2)

    p = [
        inf.probabilistic_sharpe(rng.standard_normal(500) + 0.05, 0.05)
        for _ in range(3000)
    ]

    assert np.mean(np.array(p) > 0.95) == pytest.approx(0.05, abs=0.015)


def test_expected_maximum_matches_simulation():
    draws = np.random.default_rng(3).standard_normal((40_000, 50)).max(axis=1).mean()
    assert inf.expected_maximum_sharpe(50, 1.0) == pytest.approx(draws, rel=0.02)


def test_effective_trials_limits():
    rng = np.random.default_rng(4)
    noise = rng.standard_normal((5000, 20))
    assert inf.effective_trials(noise) == pytest.approx(20, abs=0.5)
    copies = noise[:, :1] + 1e-6 * noise
    assert inf.effective_trials(copies) == pytest.approx(1, abs=0.01)
    assert inf.effective_trials(noise[:, :1]) == 1


# Probability of overfitting


def test_fast_cross_validation_matches_a_direct_loop():
    x = np.random.default_rng(5).normal(0.02, 1, (120, 7))
    fast = inf.probability_of_overfitting(x, blocks=6)
    parts = np.split(x, 6)
    below = []

    for pick in combinations(range(6), 3):
        a = np.concatenate([parts[i] for i in pick])
        b = np.concatenate([parts[i] for i in range(6) if i not in pick])
        winner = np.argmax(a.mean(0) / a.std(0, ddof=1))
        other = b.mean(0) / b.std(0, ddof=1)
        rank = (other <= other[winner]).sum()

        below.append(1.0 if rank < 4 else 0.5 if rank == 4 else 0.0)

    assert fast.probability == pytest.approx(np.mean(below))


def test_probability_of_overfitting_separates_skill_from_noise():
    rng = np.random.default_rng(6)

    noise = [
        inf.probability_of_overfitting(rng.standard_normal((500, 20)), 10).probability
        for _ in range(100)
    ]

    assert np.mean(noise) == pytest.approx(0.5, abs=0.08)
    skill = []

    for _ in range(100):
        x = rng.standard_normal((500, 20))
        x[:, 3] += 0.3
        skill.append(inf.probability_of_overfitting(x, 10).probability)

    assert np.mean(skill) < 0.01


def test_odd_number_of_blocks_is_refused():
    with pytest.raises(ValueError):
        inf.probability_of_overfitting(np.zeros((100, 2)), blocks=5)


# Data snooping


def test_bootstrap_counts_use_every_draw_and_long_blocks():
    counts = inf.bootstrap_counts(300, 50, 20, np.random.default_rng(7))
    np.testing.assert_allclose(counts.sum(axis=1), 300)
    same = (np.diff(counts, axis=1) == 0).mean()
    alone = inf.bootstrap_counts(300, 50, 1, np.random.default_rng(7))
    assert same > (np.diff(alone, axis=1) == 0).mean() + 0.3


def test_long_run_deviation_matches_the_bootstrap():
    rng = np.random.default_rng(8)
    e = rng.standard_normal(2001)
    x = (e[1:] + 0.6 * e[:-1])[:, None]
    means = inf.bootstrap_counts(2000, 4000, 10, rng) @ x / 2000
    assert inf._long_run_sd(x, 10)[0] == pytest.approx(
        means.std() * np.sqrt(2000), rel=0.04
    )


def test_snooping_tests_have_the_right_size():
    rng = np.random.default_rng(9)

    p = np.array(
        [
            [t.reality_check, t.spa]
            for t in (
                inf.data_snooping_test(rng.standard_normal((400, 15)), 300, 2, s)
                for s in range(400)
            )
        ]
    )

    for column in p.T:
        assert 0.02 < np.mean(column < 0.05) < 0.09


def test_poor_strategies_hurt_the_reality_check_more_than_spa():
    rng = np.random.default_rng(10)
    good = rng.standard_normal((1000, 1)) + 0.2  # t-statistic around 6
    awful = rng.standard_normal((1000, 40)) * 4 - 1.0
    result = inf.data_snooping_test(np.hstack([good, awful]), 1000, 2)
    assert result.spa < 0.05 < result.reality_check


def test_single_strategy_reduces_to_a_one_sided_test():
    x = np.random.default_rng(11).standard_normal((2000, 1)) + 0.04
    expected = norm.sf(x.mean() / x.std() * np.sqrt(2000))
    assert inf.data_snooping_test(x, 5000, 1).spa == pytest.approx(expected, abs=0.015)
