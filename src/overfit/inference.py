"""Corrections for selection among many strategies.

Sharpe ratios are per period (daily) inside this module, unless stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew

EULER = 0.5772156649015329


# -----------------------------------------------------------------------------
# Sharpe ratio, corrected for the number of trials
# -----------------------------------------------------------------------------


def sharpe(returns: np.ndarray) -> np.ndarray:
    returns = np.asarray(returns, dtype=float)
    return returns.mean(axis=0) / returns.std(axis=0, ddof=1)


def probabilistic_sharpe(returns: np.ndarray, benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe ratio exceeds `benchmark` (Bailey, Lopez de Prado, 2012).

    Accounts for the length of the sample, skewness and fat tails.
    """

    x = np.asarray(returns, dtype=float)
    s = float(sharpe(x))
    variance = 1.0 - skew(x) * s + (kurtosis(x, fisher=False) - 1.0) / 4.0 * s**2

    return float(norm.cdf((s - benchmark) * np.sqrt(len(x) - 1) / np.sqrt(variance)))


def expected_maximum_sharpe(trials: float, variance: float) -> float:
    """Expected best Sharpe ratio among `trials` independent strategies without any skill."""

    if trials <= 1.0:
        return 0.0

    # Approximation of the expected maximum of normal draws.
    a, b = norm.ppf(1.0 - 1.0 / trials), norm.ppf(1.0 - 1.0 / (trials * np.e))

    return float(np.sqrt(variance) * ((1.0 - EULER) * a + EULER * b))


def effective_trials(returns: np.ndarray) -> float:
    """Number of independent trials implied by the average correlation between strategies."""

    n = returns.shape[1]

    if n == 1:
        return 1.0

    corr = np.corrcoef(returns, rowvar=False)
    average = (corr.sum() - n) / (n * (n - 1))

    return float(max(average, 0.0) + (1.0 - max(average, 0.0)) * n)


def deflated_sharpe(returns: np.ndarray, trials: float | None = None) -> float:
    """Probabilistic Sharpe ratio of the best strategy, measured against the luck of the draw
    (Bailey and Lopez de Prado, 2014). Above 0.95, the edge is significant at 5%.
    """

    ratios = sharpe(returns)
    trials = effective_trials(returns) if trials is None else trials
    hurdle = expected_maximum_sharpe(trials, float(np.var(ratios, ddof=1)))

    return probabilistic_sharpe(returns[:, int(np.argmax(ratios))], hurdle)


# -----------------------------------------------------------------------------
# Probability of backtest overfitting
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Overfitting:
    probability: float  # share of splits where the winner ends below the median
    logits: np.ndarray
    in_sample: np.ndarray  # Sharpe ratio of the winner, per split
    out_of_sample: np.ndarray


def probability_of_overfitting(returns: np.ndarray, blocks: int = 16) -> Overfitting:
    """Combinatorially symmetric cross-validation (Bailey et al., 2017).

    The sample is cut into blocks. For each way of using half of them as in-sample data, the
    best strategy is picked there and ranked on the other half.
    """

    if blocks % 2:
        raise ValueError("the number of blocks must be even")

    x = np.asarray(returns, dtype=float)
    size = len(x) // blocks

    # Sums per block are enough to get the Sharpe ratio of any combination of blocks.
    cut = x[-size * blocks :].reshape(blocks, size, -1)
    total, squares = cut.sum(axis=1), (cut**2).sum(axis=1)
    picks = list(combinations(range(blocks), blocks // 2))
    chosen = np.zeros((len(picks), blocks))
    chosen[np.arange(len(picks))[:, None], np.array(picks)] = 1.0
    n = size * blocks // 2

    def ratio(mask: np.ndarray) -> np.ndarray:
        mean = mask @ total / n
        return mean / np.sqrt((mask @ squares - n * mean**2) / (n - 1))

    # Every combination, and its complement.
    inside, outside = ratio(chosen), ratio(1.0 - chosen)
    winner = inside.argmax(axis=1)
    rows = np.arange(len(picks))

    # Relative rank of the in-sample winner on the other half.
    rank = rankdata(outside, axis=1)[rows, winner] / (x.shape[1] + 1.0)
    logits = np.log(rank / (1.0 - rank))
    # With an odd number of strategies the winner can be exactly the median: count it as half.
    probability = np.mean(logits < 0) + 0.5 * np.mean(logits == 0)

    return Overfitting(
        float(probability), logits, inside[rows, winner], outside[rows, winner]
    )


# -----------------------------------------------------------------------------
# Data-snooping tests
# -----------------------------------------------------------------------------


def bootstrap_counts(n: int, draws: int, mean_block: float, rng) -> np.ndarray:
    """Stationary bootstrap, as the number of times each date appears in each resample.

    Resampled means are then a single matrix product, whatever the number of strategies.
    """

    counts = np.zeros((draws, n))
    steps = np.arange(n)

    for d in range(draws):
        new = rng.random(n) < 1.0 / mean_block
        new[0] = True
        starts = rng.integers(0, n, size=n)
        origin = np.maximum.accumulate(np.where(new, steps, 0))
        index = (starts[origin] + steps - origin) % n
        counts[d] = np.bincount(index, minlength=n)

    return counts


def _long_run_sd(x: np.ndarray, mean_block: float) -> np.ndarray:
    """Standard deviation of sqrt(n) * mean implied by the stationary bootstrap."""

    n = len(x)
    e = x - x.mean(axis=0)
    q = 1.0 / mean_block
    variance = (e**2).mean(axis=0)

    for k in range(1, min(n, int(10 * mean_block))):
        weight = (n - k) / n * (1 - q) ** k + k / n * (1 - q) ** (n - k)
        variance = variance + 2.0 * weight * (e[k:] * e[:-k]).sum(axis=0) / n

    return np.sqrt(np.maximum(variance, 1e-300))


@dataclass(frozen=True)
class DataSnooping:
    reality_check: float  # p-value of White (2000)
    spa: float  # p-value of Hansen (2005), consistent version


def data_snooping_test(
    excess: np.ndarray, draws: int = 2000, mean_block: float = 10.0, seed: int = 0
) -> DataSnooping:
    """Null hypothesis: no strategy beats the benchmark, once we admit having tried them all.

    `excess` holds returns minus the benchmark. SPA studentises each strategy and ignores the
    hopeless ones, which would otherwise make the Reality Check needlessly conservative.
    """

    x = np.asarray(excess, dtype=float)
    n = len(x)
    mean = x.mean(axis=0)
    resampled = (
        bootstrap_counts(n, draws, mean_block, np.random.default_rng(seed)) @ x / n
    )
    root = np.sqrt(n)

    # Reality Check: largest average gain, compared with centred resamples.
    best = root * mean.max()
    null = root * (resampled - mean).max(axis=1)

    # SPA: same idea with studentised gains, without the hopeless strategies.
    sd = _long_run_sd(x, mean_block)
    statistic = max(float((root * mean / sd).max()), 0.0)
    keep = root * mean / sd >= -np.sqrt(2.0 * np.log(np.log(n)))
    centred = resampled - np.where(keep, mean, 0.0)
    studentised = np.maximum((root * centred / sd).max(axis=1), 0.0)

    return DataSnooping(
        float((1 + (null >= best).sum()) / (draws + 1)),
        float((1 + (studentised >= statistic).sum()) / (draws + 1)),
    )
