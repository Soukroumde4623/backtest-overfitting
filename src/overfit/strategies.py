"""A family of textbook timing rules, the kind of grid a researcher would try."""

from __future__ import annotations

import numpy as np
import pandas as pd

LAG = 2  # signal at close t, trade at close t + 1, first return on day t + 2


def _with_modes(name: str, up: pd.Series, down: pd.Series) -> dict[str, pd.Series]:
    """Long when `up`; when `down`, either flat or short. Otherwise keep the position."""

    # 1 when the rule buys, 0 when it exits, then keep the last decision.
    raw = pd.Series(np.nan, index=up.index)
    raw[up], raw[down] = 1.0, 0.0
    flat = raw.ffill()

    return {f"{name} long/flat": flat, f"{name} long/short": 2.0 * flat - 1.0}


def positions(prices: pd.Series) -> pd.DataFrame:
    """Position decided at each close by every rule."""

    out: dict[str, pd.Series] = {}
    averages = {
        n: prices.rolling(n).mean() for n in (5, 10, 20, 50, 100, 150, 200, 250)
    }

    for fast in (5, 10, 20, 50):
        for slow in (50, 100, 150, 200, 250):
            if fast >= slow:
                continue

            for band in (0.0, 0.01):
                ratio = averages[fast] / averages[slow] - 1.0
                out |= _with_modes(
                    f"MA {fast}/{slow} band {band:.0%}", ratio > band, ratio < -band
                )

    for n in (10, 21, 63, 126, 189, 252):
        past = prices / prices.shift(n) - 1.0
        out |= _with_modes(f"Momentum {n}", past > 0, past <= 0)

    for n in (20, 55, 100, 200):
        high, low = prices.rolling(n).max(), prices.rolling(n).min()
        out |= _with_modes(f"Breakout {n}", prices >= high, prices <= low)

    vol = prices.pct_change().rolling(63).std()

    for n in (1, 2, 3, 5, 10):
        # Recent move, in units of its usual size.
        z = (prices / prices.shift(n) - 1.0) / (vol * np.sqrt(n))

        for threshold in (0.5, 1.0, 1.5):
            out |= _with_modes(
                f"Reversal {n} at {threshold}", z < -threshold, z > threshold
            )

    return pd.DataFrame(out)


def strategy_returns(prices: pd.Series, cost_bps: float = 2.0) -> pd.DataFrame:
    """Daily net returns of every rule, from the first day all of them are defined."""

    # The position decided at close t earns the return of day t + 2.
    held = positions(prices).shift(LAG).dropna()
    returns = prices.pct_change().reindex(held.index)
    trades = held.diff().abs()
    trades.iloc[0] = held.iloc[0].abs()

    return held.mul(returns, axis=0) - trades * cost_bps / 1e4
